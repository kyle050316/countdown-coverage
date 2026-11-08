"""Budgeted fresh-on-policy experiment; one update per rollout, with shared loss.

binary is a GRPO-style standardized-correctness first-update baseline, not a
full ms-swift/GRPO reproduction. Singleton weights are never group-normalized.
"""
import argparse
import ast
from collections import Counter
import json
import math
from pathlib import Path
import random
import signal
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core import metrics, prompt, verify
from rewards import METHODS, update_lambda, weights

STOP = False


def request_stop(*_):
    global STOP
    STOP = True


def rows(path):
    return [json.loads(s) for s in Path(path).read_text().splitlines() if s]


def dump(path, obj):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(obj, indent=2) + '\n')
    temporary.replace(path)


def should_stop(a):
    return STOP or time.time() >= a.deadline or (Path(a.root)/'STOP_REQUESTED').exists()


def setup(a):
    from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig
    from peft import LoraConfig, PeftModel, get_peft_model
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError('Requires BF16 CUDA GPU')
    tokenizer = AutoTokenizer.from_pretrained(a.model_path, padding_side='left', local_files_only=True)
    base = AutoModelForCausalLM.from_pretrained(a.model_path, local_files_only=True,
        torch_dtype=torch.bfloat16, attn_implementation='sdpa').to('cuda')
    eos = base.generation_config.eos_token_id
    eos = eos if isinstance(eos, list) else [eos]
    if tokenizer.pad_token_id is None: tokenizer.pad_token_id = eos[0]
    model = PeftModel.from_pretrained(base, a.init, is_trainable=True) if a.init else get_peft_model(base,
        LoraConfig(r=16, lora_alpha=32, lora_dropout=0., target_modules='all-linear', bias='none', task_type='CAUSAL_LM'))
    for module in model.modules():
        if isinstance(module, torch.nn.Dropout): module.p=0.
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    model.enable_input_require_grads()
    gen = GenerationConfig(do_sample=True, temperature=1., top_p=1., top_k=0,
        repetition_penalty=1., num_beams=1, max_new_tokens=a.max_tokens,
        eos_token_id=eos, pad_token_id=tokenizer.pad_token_id, use_cache=True)
    model.print_trainable_parameters()
    return model, tokenizer, gen, eos


def token_logps(model, ids, attention, prefix):
    pos=(attention.cumsum(-1)-1).clamp_min(0)
    logits=model(input_ids=ids, attention_mask=attention, position_ids=pos,
                 use_cache=False).logits[:,prefix-1:-1,:].float()
    labels=ids[:,prefix:]
    return -F.cross_entropy(logits.reshape(-1,logits.size(-1)),labels.reshape(-1),reduction='none').view_as(labels)


def policy_loss(logps, weight, mask, denominator):
    return -(logps*mask*weight.detach()[:,None]).sum()/denominator


@torch.no_grad()
def generate(model, tokenizer, gen, eos, row, n, check=False):
    model.eval()
    text=tokenizer.apply_chat_template(prompt(row), tokenize=False, add_generation_prompt=True)
    enc=tokenizer(text, add_special_tokens=False, return_tensors='pt').to('cuda')
    if check:
        result=model.generate(**enc,generation_config=gen,num_return_sequences=n,
                              return_dict_in_generate=True,output_scores=True)
        ids=result.sequences
    else:
        ids=model.generate(**enc,generation_config=gen,num_return_sequences=n)
    prefix=enc['input_ids'].shape[1]
    comp=ids[:,prefix:]
    terminal=torch.zeros_like(comp,dtype=torch.bool)
    for e in eos: terminal|=comp.eq(e)
    mask=(terminal.cumsum(-1)-terminal.long()).eq(0)
    attention=torch.cat([torch.ones_like(ids[:,:prefix]),mask.long()],dim=1)
    signatures, records=[],[]
    for j,length in enumerate(mask.sum(-1).tolist()):
        terminated=bool(terminal[j].any())
        answer=tokenizer.decode(comp[j,:length-int(terminated)],skip_special_tokens=False)
        ok,sig,reason=verify(answer,row['nums'],row['target'])
        if not terminated: ok,sig,reason=False,None,'truncated'
        signature=sig if ok else None
        signatures.append(signature)
        records.append({'text':answer,'signature':signature,'reason':reason,'correct':ok,'length':length})
    result_group={'ids':ids,'attention':attention,'mask':mask,'prefix':prefix,
                  'signatures':signatures,'samples':records,'row':row}
    if check:
        sampled=torch.stack([F.log_softmax(s.float(),dim=-1).gather(1,comp[:,j:j+1]).squeeze(1)
                             for j,s in enumerate(result.scores)],dim=1)
        forced=torch.cat([token_logps(model,ids[j:j+4],attention[j:j+4],prefix) for j in range(0,n,4)])
        difference=(sampled-forced)[mask].abs()
        result_group['logp_check']={'max_abs':difference.max().item(),'mean_abs':difference.mean().item()}
        if difference.max().item()>.25: raise RuntimeError('Generation vs teacher-forced log-prob mismatch')
    return result_group


def save(model, tokenizer, out, a, step, optimizer=None, extra=None, rng=None):
    out=Path(out)
    out.mkdir(parents=True,exist_ok=False)
    model.save_pretrained(out)
    tokenizer.save_pretrained(out)
    dump(out/'run.json',{**vars(a),'step':step,**(extra or {})})
    if optimizer:
        torch.save({'optimizer':optimizer.state_dict(),'step':step,'torch_rng':torch.get_rng_state(),
                    'cuda_rng':torch.cuda.get_rng_state_all(),'python_rng':rng.getstate() if rng else None,
                    'extra':extra or {}},out/'training_state.pt')
    (out/'COMPLETE').write_text('Checkpoint fully saved.\n')


def evaluate(model, tokenizer, gen, eos, data, count, batch, out, a, seed):
    results=[]
    start=time.monotonic()
    out=Path(out)
    out.parent.mkdir(parents=True,exist_ok=True)
    # Validation must not change the following training rollouts' RNG stream.
    with torch.random.fork_rng(devices=[0]):
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        with out.open('x') as f:
            for row in data:
                if should_stop(a): break
                sigs, records=[],[]
                for j in range(0,count,batch):
                    g=generate(model,tokenizer,gen,eos,row,min(batch,count-j))
                    sigs.extend(g['signatures']);records.extend(g['samples'])
                stats=metrics(sigs)
                stats.update(invalid=sum(s['reason'] not in ('correct','wrong_value') for s in records)/count,
                             length=sum(s['length'] for s in records)/count,
                             all_plus=sum(is_all_plus(s['text']) for s in records)/count)
                result={**row,'metrics':stats,'samples':records}
                f.write(json.dumps(result)+'\n');f.flush();results.append(result)
                if len(results)%16==0: print('EVAL_PROGRESS',len(results),len(data),flush=True)
    numeric=['q','D2','D8','D16','D32','pass8','pass16','pass32','invalid','length','all_plus']
    summary={k:sum(r['metrics'][k] for r in results)/len(results) for k in numeric if results and k in results[0]['metrics']}
    summary.update(problems=len(results),expected_problems=len(data),samples=count,complete=len(results)==len(data),
                   multi_class_questions=sum(r['metrics']['unique']>=2 for r in results),
                   solved_questions=sum(r['metrics']['C']>0 for r in results),seconds=time.monotonic()-start)
    dump(str(out)+'.summary.json',summary)
    print('EVAL',json.dumps(summary),flush=True)
    return summary


def is_all_plus(text):
    try:
        ops=[type(n.op) for n in ast.walk(ast.parse(text,mode='eval')) if isinstance(n,ast.BinOp)]
        return len(ops)==3 and all(x is ast.Add for x in ops)
    except (SyntaxError,ValueError): return False


def warm(model, tokenizer, gen, eos, a, out, optimizer, rng):
    data=rows(a.file)
    validation=rows(a.val_file)[:a.val_limit]
    examples=[]
    for row in data:
        prefix=tokenizer(tokenizer.apply_chat_template(prompt(row),tokenize=False,add_generation_prompt=True),add_special_tokens=False)['input_ids']
        answer=tokenizer(row['answer'],add_special_tokens=False)['input_ids']+[tokenizer.eos_token_id]
        assert verify(row['answer'],row['nums'],row['target'])[0]
        assert len(answer)<=a.max_tokens
        examples.append((prefix,answer))
    total=a.epochs*math.ceil(len(examples)/a.sft_batch)
    step=0
    with (out/'warm.jsonl').open('x') as log:
        for epoch in range(1,a.epochs+1):
            order=list(range(len(examples)));rng.shuffle(order)
            for i in range(0,len(order),a.sft_batch):
                if should_stop(a): break
                ids_batch=order[i:i+a.sft_batch]
                optimizer.zero_grad(set_to_none=True);model.train()
                value=0.
                for j in range(0,len(ids_batch),a.micro):
                    batch=[examples[k] for k in ids_batch[j:j+a.micro]]
                    length=max(len(p)+len(r) for p,r in batch)
                    ids=torch.full((len(batch),length),tokenizer.pad_token_id,dtype=torch.long,device='cuda')
                    attention=torch.zeros_like(ids)
                    labels=torch.full_like(ids,-100)
                    for k,(p,r) in enumerate(batch):
                        ids[k,:len(p)+len(r)]=torch.tensor(p+r,device='cuda')
                        attention[k,:len(p)+len(r)]=1
                        labels[k,len(p):len(p)+len(r)]=torch.tensor(r,device='cuda')
                    logits=model(input_ids=ids,attention_mask=attention,use_cache=False).logits[:,:-1,:].float()
                    ce=F.cross_entropy(logits.reshape(-1,logits.size(-1)),labels[:,1:].reshape(-1),ignore_index=-100,reduction='none').view(len(batch),-1)
                    loss=(ce.sum(-1)/(labels[:,1:]!=-100).sum(-1)).sum()/len(ids_batch)
                    if not torch.isfinite(loss):raise RuntimeError('Nonfinite SFT loss')
                    loss.backward();value+=loss.item()
                step+=1
                lr=a.lr*min(1.,step/max(1,math.ceil(total*.05)))
                for group in optimizer.param_groups:group['lr']=lr
                norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
                if not torch.isfinite(norm):raise RuntimeError('Nonfinite SFT gradient')
                optimizer.step()
                record={'epoch':epoch,'step':step,'loss':value,'lr':lr,'grad_norm':float(norm),'time':time.time()}
                log.write(json.dumps(record)+'\n');log.flush()
                if step%16==0:print('WARM',json.dumps(record),flush=True)
            checkpoint=out/f'epoch_{epoch}'
            save(model,tokenizer,checkpoint,a,step,optimizer,{'epoch':epoch},rng)
            if should_stop(a):break
            evaluate(model,tokenizer,gen,eos,validation,a.val_samples,a.responses,out/f'val_epoch_{epoch}.jsonl',a,12345)
    dump(out/'completed.json',{'mode':'warm','steps':step,'epochs':epoch,'interrupted':should_stop(a)})


def train(model,tokenizer,gen,eos,a,out,optimizer,rng):
    data=rows(a.file)
    val=rows(a.val_file)[:a.val_limit]
    lam,ema=1.,None
    trainable=[p for p in model.parameters() if p.requires_grad]
    optimizer_steps=0
    with (out/'train.jsonl').open('x') as log,(out/'samples.jsonl').open('x') as samples:
        for step in range(1,a.steps+1):
            if should_stop(a):break
            start=time.monotonic();torch.cuda.reset_peak_memory_stats()
            groups=[];statistics=[]
            for index,row in enumerate(rng.sample(data,a.prompts)):
                g=generate(model,tokenizer,gen,eos,row,a.responses,check=step==1 and index==0)
                w,stats=weights(g['signatures'],a.method,lam,a.target_n)
                g['weight']=torch.tensor(w,dtype=torch.float32,device='cuda')
                groups.append(g);statistics.append(stats)
                samples.write(json.dumps({**row,'step':step,'group_index':index,'lambda':lam,'weights':w,'samples':g['samples']})+'\n')
            samples.flush()
            optimizer.zero_grad(set_to_none=True);model.train()
            value=0.;before=[p.detach().clone() for p in trainable]
            active=any(g['weight'].abs().max().item()>1e-12 for g in groups)
            for g in groups:
                if g['weight'].abs().max().item()<=1e-12:continue
                for j in range(0,a.responses,a.micro):
                    sl=slice(j,j+a.micro)
                    lp=token_logps(model,g['ids'][sl],g['attention'][sl],g['prefix'])
                    loss=policy_loss(lp,g['weight'][sl],g['mask'][sl],a.prompts*a.responses)
                    if not torch.isfinite(loss):raise RuntimeError('Nonfinite policy loss')
                    loss.backward();value+=loss.item()
            norm=torch.nn.utils.clip_grad_norm_(trainable,1.)
            if not torch.isfinite(norm):raise RuntimeError('Nonfinite gradient')
            lr=a.lr*min(1.,step/a.lr_warmup_steps)
            for group in optimizer.param_groups:group['lr']=lr
            # No Adam momentum-only drift when the complete rollout has zero weights.
            # Count rollout attempts and optimizer steps separately for every method.
            if active:
                optimizer.step();optimizer_steps+=1
            update=math.sqrt(sum((p.detach().float()-b.float()).square().sum().item() for p,b in zip(trainable,before)))
            stats={k:sum(s[k] for s in statistics)/a.prompts for k in statistics[0]}
            old_lam=lam
            if a.method=='adaptive':lam,ema=update_lambda(lam,ema,stats['q'],a.qmin)
            torch.cuda.synchronize()
            record={**stats,'step':step,'loss':value,'lr':lr,'grad_norm':float(norm),'parameter_update_norm':update,
                    'optimizer_steps':optimizer_steps,'skipped_zero_weights':not active,'lambda':old_lam,'lambda_next':lam,'q_ema':ema,'qmin':a.qmin,
                    'lambda_at_cap':lam==5.,'seconds':time.monotonic()-start,'time':time.time(),'peak_gb':torch.cuda.max_memory_allocated()/1e9,
                    'generated_tokens':sum(s['length'] for g in groups for s in g['samples']),
                    'all_plus':sum(is_all_plus(s['text']) for g in groups for s in g['samples'])/(a.prompts*a.responses),
                    'reasons':dict(Counter(s['reason'] for g in groups for s in g['samples']))}
            if 'logp_check' in groups[0]:record['logp_check']=groups[0]['logp_check']
            log.write(json.dumps(record)+'\n');log.flush();print('TRAIN',json.dumps(record),flush=True)
            dump(out/'progress.json',record)
            if a.val_every and step%a.val_every==0 and not should_stop(a):
                evaluate(model,tokenizer,gen,eos,val,a.val_samples,a.responses,out/f'val_{step:04}.jsonl',a,12345)
            if step%a.save_every==0:
                save(model,tokenizer,out/f'checkpoint_{step:04}',a,step,optimizer,{'lambda':lam,'q_ema':ema},rng)
            if should_stop(a):break
        else:
            step=a.steps
    actual=record['step'] if 'record' in locals() else 0
    save(model,tokenizer,out/'final',a,actual,optimizer,{'lambda':lam,'q_ema':ema,'optimizer_steps':optimizer_steps},rng)
    dump(out/'completed.json',{'mode':'train','steps':actual,'expected_steps':a.steps,'complete':actual==a.steps,'interrupted':should_stop(a)})


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('mode',choices=['warm','train','eval'])
    ap.add_argument('--root',required=True)
    ap.add_argument('--model-path',required=True)
    ap.add_argument('--init')
    ap.add_argument('--file',required=True)
    ap.add_argument('--out',required=True)
    ap.add_argument('--val-file')
    ap.add_argument('--method',choices=METHODS,default='binary')
    ap.add_argument('--seed',type=int,default=0)
    ap.add_argument('--lr',type=float,default=3e-6)
    ap.add_argument('--lr-warmup-steps',type=int,default=10)
    ap.add_argument('--micro',type=int,default=4)
    ap.add_argument('--responses',type=int,default=16)
    ap.add_argument('--prompts',type=int,default=4)
    ap.add_argument('--target-n',type=int,default=8)
    ap.add_argument('--max-tokens',type=int,default=128)
    ap.add_argument('--steps',type=int,default=100)
    ap.add_argument('--qmin',type=float,default=0.)
    ap.add_argument('--save-every',type=int,default=50)
    ap.add_argument('--val-every',type=int,default=50)
    ap.add_argument('--val-limit',type=int,default=32)
    ap.add_argument('--val-samples',type=int,default=16)
    ap.add_argument('--samples',type=int,default=32)
    ap.add_argument('--limit',type=int,default=0)
    ap.add_argument('--epochs',type=int,default=3)
    ap.add_argument('--sft-batch',type=int,default=16)
    ap.add_argument('--deadline',type=float,default=float('inf'))
    a=ap.parse_args()
    assert a.micro>0 and a.responses>=a.target_n and a.prompts>0
    assert not Path(a.out).exists(),'Never overwrite an earlier run'
    signal.signal(signal.SIGTERM,request_stop);signal.signal(signal.SIGINT,request_stop)
    from transformers import set_seed
    set_seed(a.seed);rng=random.Random(a.seed)
    model,tokenizer,gen,eos=setup(a)
    if a.mode=='eval':
        data=rows(a.file)
        if a.limit:data=data[:a.limit]
        dump(str(a.out)+'.config.json',vars(a))
        evaluate(model,tokenizer,gen,eos,data,a.samples,a.responses,a.out,a,a.seed)
        return
    out=Path(a.out);out.mkdir(parents=True)
    dump(out/'config.json',{**vars(a),'generation':gen.to_dict(),'lora_targets':'all-linear','lora_rank':16,
          'loss':'sum of response token log-probs, including first EOS; divided by total rollout responses',
          'policy_updates_per_rollout':1,'kl_beta':0.,'entropy_bonus':0.,'skip_all_zero_weight_rollout':True})
    optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=a.lr,weight_decay=0.)
    (warm if a.mode=='warm' else train)(model,tokenizer,gen,eos,a,out,optimizer,rng)


if __name__=='__main__':main()
