"""Single-GPU, fresh-on-policy implementation of proposal Eq. (9).

Run --help. No TRL private methods, value model, vLLM, or reference model.
Each update samples m complete groups, then accumulates microbatch gradients,
then takes exactly ONE optimizer step. Never resample zero-reward groups.
"""
import argparse
import json
import random
import time
from collections import Counter
from pathlib import Path
import torch
import torch.nn.functional as F
from core import group_statistics, metrics, prompt, verify

MODEL = 'Qwen/Qwen2.5-0.5B-Instruct'
REVISION = '7ae557604adf67be50417f59c2c2f167def9a775'
B, M, LMAX = 8, 8, 64  # group size, problems/update, completion limit
LR = 5e-5
EPSILON = .2
MICRO = 2  # Gradient microbatch in responses; does not change B or m.


def read_rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line]


def token_logps(model, ids, attention, prompt_len):
    # Explicit positions match generation with left padding if padding is added.
    positions = (attention.cumsum(-1) - 1).clamp_min(0)
    logits = model(input_ids=ids, attention_mask=attention, position_ids=positions,
                   use_cache=False).logits[:, prompt_len - 1:-1, :].float()
    labels = ids[:, prompt_len:]
    return -F.cross_entropy(logits.reshape(-1, logits.size(-1)), labels.reshape(-1),
                            reduction='none').view_as(labels)


def policy_loss(new, old, advantage, mask, total_responses, max_length=LMAX):
    ratio = (new - old).exp()
    a = advantage.detach().unsqueeze(-1)
    objective = torch.minimum(ratio * a, ratio.clamp(1 - EPSILON, 1 + EPSILON) * a)
    # Every microbatch shares the FULL update denominator. Do not divide again.
    return -(objective * mask).sum() / (total_responses * max_length)


def setup(init=None, model_path=None):
    from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig
    from peft import LoraConfig, PeftModel, get_peft_model
    if not torch.cuda.is_available():
        raise RuntimeError('Cloud training requires an NVIDIA CUDA GPU; core tests run on CPU.')
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError('This recipe expects BF16 (RTX 3090/4090, A40, A100 etc.).')
    source = str(Path(model_path).resolve()) if model_path else MODEL
    if model_path and not Path(source).is_dir():
        raise ValueError('model-path must be the local directory of the pinned Qwen snapshot')
    source_kwargs = {} if model_path else {'revision': REVISION}
    # A local directory also avoids tokenizer metadata API calls in offline mode.
    tokenizer = AutoTokenizer.from_pretrained(source, padding_side='left', **source_kwargs)
    base = AutoModelForCausalLM.from_pretrained(source, **source_kwargs,
        torch_dtype=torch.bfloat16, attn_implementation='sdpa').to('cuda')
    eos = base.generation_config.eos_token_id
    eos = eos if isinstance(eos, list) else [eos]
    if tokenizer.pad_token_id is None: tokenizer.pad_token_id = eos[0]
    # Construct a fresh config: do not inherit Qwen's top-k/top-p defaults.
    gen = GenerationConfig(do_sample=True, temperature=1., top_k=0, top_p=1.,
        repetition_penalty=1., num_beams=1, max_new_tokens=LMAX,
        eos_token_id=eos, pad_token_id=tokenizer.pad_token_id, use_cache=True)
    if init:
        model = PeftModel.from_pretrained(base, init, is_trainable=True)
    else:
        model = get_peft_model(base, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.,
            target_modules=['q_proj', 'v_proj'], bias='none', task_type='CAUSAL_LM'))
    for module in model.modules():
        if isinstance(module, torch.nn.Dropout): module.p = 0.
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    model.enable_input_require_grads()
    model.print_trainable_parameters()
    return model, tokenizer, gen, eos


@torch.no_grad()
def sample_group(model, tokenizer, gen, eos, row, count):
    model.eval()
    text = tokenizer.apply_chat_template(prompt(row), tokenize=False, add_generation_prompt=True)
    enc = tokenizer(text, add_special_tokens=False, return_tensors='pt').to('cuda')
    ids = model.generate(**enc, generation_config=gen, num_return_sequences=count)
    P = enc['input_ids'].shape[1]
    completion = ids[:, P:]
    is_eos = torch.zeros_like(completion, dtype=torch.bool)
    for e in eos: is_eos |= completion.eq(e)
    # Include the FIRST EOS score; exclude only positions AFTER it.
    mask = (is_eos.cumsum(-1) - is_eos.long()).eq(0)
    attention = torch.cat([torch.ones_like(ids[:, :P]), mask.long()], dim=1)
    signatures, texts, reasons = [], [], []
    lengths = mask.sum(-1).tolist()
    for i, length in enumerate(lengths):
        terminated = bool(is_eos[i].any())
        tokens = completion[i, :length - int(terminated)]
        answer = tokenizer.decode(tokens, skip_special_tokens=False)
        ok, sig, reason = verify(answer, row['nums'], row['target'])
        if not terminated: ok, sig, reason = False, None, 'truncated'
        signatures.append(sig if ok else None)
        texts.append(answer)
        reasons.append(reason)
    return {'ids': ids, 'attention': attention, 'mask': mask, 'P': P,
            'signatures': signatures, 'texts': texts, 'reasons': reasons, 'lengths': lengths}


def save(model, tokenizer, path, args, step):
    path.mkdir(parents=True, exist_ok=False)
    model.save_pretrained(path)
    tokenizer.save_pretrained(path)
    (path / 'run.json').write_text(json.dumps({**vars(args), 'step': step, 'base': MODEL,
        'revision': REVISION, 'B': B, 'm': M, 'Lmax': LMAX,
        'note': 'Adapter snapshot; not an optimizer/RNG resume checkpoint'}, indent=2))


def evaluate(model, tokenizer, gen, eos, rows, samples, batch, outfile):
    results = []
    start = time.perf_counter()
    with Path(outfile).open('x') as f:
        for row in rows:
            sigs, records = [], []
            for n in range(0, samples, batch):
                group = sample_group(model, tokenizer, gen, eos, row, min(batch, samples - n))
                sigs.extend(group['signatures'])
                records.extend({'text': t, 'reason': r, 'length': l, 'signature': s}
                    for t, r, l, s in zip(group['texts'], group['reasons'], group['lengths'], group['signatures']))
            stats = metrics(sigs)
            stats['length'] = sum(r['length'] for r in records) / samples
            stats['invalid'] = sum(r['reason'] not in ('correct', 'wrong_value') for r in records) / samples
            result = {**row, 'metrics': stats, 'samples': records}
            f.write(json.dumps(result) + '\n')
            f.flush()
            results.append(result)
    keys = ['q', 'D1', 'D2', 'D4', 'D8', 'D16', 'D32', 'pass16', 'length', 'invalid']
    means = {k: sum(r['metrics'][k] for r in results) / len(results) for k in keys if k in results[0]['metrics']}
    means.update(problems=len(rows), samples=samples, seconds=time.perf_counter() - start)
    print('EVAL', json.dumps(means), flush=True)
    Path(str(outfile) + '.summary.json').write_text(json.dumps(means, indent=2))
    return means


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['train', 'eval', 'warm'])
    ap.add_argument('--data', default='data')
    ap.add_argument('--out', required=True)
    ap.add_argument('--init', help='Shared warm-start adapter or adapter to evaluate')
    ap.add_argument('--model-path', help='Local directory of the pinned Qwen snapshot for offline loading')
    ap.add_argument('--method', choices=['coverage', 'matched', 'binary', 'naive'], default='coverage')
    ap.add_argument('--steps', type=int, default=300)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--micro', type=int, default=MICRO)
    ap.add_argument('--val-every', type=int, default=100)
    ap.add_argument('--split', choices=['val', 'test'], default='val')
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--samples', type=int, default=64)
    ap.add_argument('--sample-batch', type=int, default=B)
    args = ap.parse_args()
    assert args.micro >= 1 and args.steps >= 1 and args.samples >= 1
    assert not Path(args.out).exists(), 'Use a new output path to prevent mixing experiments.'
    from transformers import set_seed
    set_seed(args.seed)
    model, tokenizer, gen, eos = setup(args.init, args.model_path)
    rng = random.Random(args.seed)
    if args.mode == 'eval':
        rows = read_rows(Path(args.data) / f'{args.split}.jsonl')
        if args.limit: rows = rows[:args.limit]
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        evaluate(model, tokenizer, gen, eos, rows, args.samples, args.sample_batch, args.out)
        return
    out = Path(args.out)
    out.mkdir(parents=True)
    (out / 'config.json').write_text(json.dumps({**vars(args), 'base': MODEL, 'revision': REVISION,
        'B': B, 'm': M, 'Lmax': LMAX, 'lr': LR, 'generation': gen.to_dict()}, indent=2))
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=LR, weight_decay=0.)
    if args.mode == 'warm':
        rows = read_rows(Path(args.data) / 'warm.jsonl')
        rng.shuffle(rows)
        model.train()
        for i, row in enumerate(rows):
            text = tokenizer.apply_chat_template(prompt(row), tokenize=False, add_generation_prompt=True)
            prefix = tokenizer(text, add_special_tokens=False)['input_ids']
            answer = tokenizer(row['answer'], add_special_tokens=False)['input_ids'] + [tokenizer.eos_token_id]
            if len(answer) > LMAX: raise ValueError('Warm-start answer exceeds response limit')
            ids = torch.tensor([prefix + answer], device='cuda')
            optimizer.zero_grad(set_to_none=True)
            loss = -token_logps(model, ids, torch.ones_like(ids), len(prefix)).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
            if (i + 1) % 32 == 0: print('WARM', i + 1, float(loss), flush=True)
        save(model, tokenizer, out / 'final', args, len(rows))
        return
    rows = read_rows(Path(args.data) / 'train.jsonl')
    val = read_rows(Path(args.data) / 'val.jsonl')[:64]
    with (out / 'train.jsonl').open('w') as log:
        for step in range(1, args.steps + 1):
            torch.cuda.synchronize()
            start = time.perf_counter()
            torch.cuda.reset_peak_memory_stats()
            # Complete groups always stay intact when rewards are computed.
            groups, statistics = [], []
            for row in rng.sample(rows, M):
                g = sample_group(model, tokenizer, gen, eos, row, B)
                A, stats = group_statistics(g['signatures'], args.method)
                g['A'] = torch.tensor(A, device='cuda', dtype=torch.float32)
                with torch.no_grad():
                    g['old'] = torch.cat([token_logps(model, g['ids'][s:s+args.micro],
                        g['attention'][s:s+args.micro], g['P']) for s in range(0, B, args.micro)])
                groups.append(g)
                statistics.append(stats)
            optimizer.zero_grad(set_to_none=True)
            model.train()
            loss_value, max_logp_delta, clipped, total_tokens = 0., 0., 0, 0
            for g in groups:
                for s in range(0, B, args.micro):
                    sl = slice(s, s + args.micro)
                    lp = token_logps(model, g['ids'][sl], g['attention'][sl], g['P'])
                    loss = policy_loss(lp, g['old'][sl], g['A'][sl], g['mask'][sl], M * B)
                    if not torch.isfinite(loss): raise RuntimeError('Non-finite loss')
                    loss.backward()
                    loss_value += loss.item()
                    with torch.no_grad():
                        delta = lp - g['old'][sl]
                        max_logp_delta = max(max_logp_delta, delta[g['mask'][sl]].abs().max().item())
                        ratio = delta.exp()
                        clipped += (((ratio < 1-EPSILON) | (ratio > 1+EPSILON)) & g['mask'][sl]).sum().item()
                        total_tokens += g['mask'][sl].sum().item()
            # Clipping/Adam are optimizer choices, not an unbiased-update theorem.
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            if not torch.isfinite(norm): raise RuntimeError('Non-finite gradient')
            optimizer.step()  # exactly one update, only after every microbatch
            torch.cuda.synchronize()
            record = {k: sum(s[k] for s in statistics) / M for k in statistics[0]}
            reasons = Counter(r for g in groups for r in g['reasons'])
            record.update(step=step, loss=loss_value, grad_norm=float(norm),
                max_old_new_logp_delta=max_logp_delta, clip_fraction=clipped / total_tokens,
                generated_tokens=total_tokens, length=total_tokens / (M*B),
                invalid_rate=sum(n for r,n in reasons.items() if r not in ('correct','wrong_value'))/(M*B),
                truncated_rate=reasons['truncated']/(M*B), reasons=dict(reasons),
                seconds=time.perf_counter() - start, peak_gb=torch.cuda.max_memory_allocated()/1e9)
            log.write(json.dumps(record) + '\n')
            log.flush()
            print(json.dumps(record), flush=True)
            if args.val_every and step % args.val_every == 0:
                save(model, tokenizer, out / f'step-{step}', args, step)
                # Validation must not change the future training random stream.
                with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
                    torch.manual_seed(12345)
                    torch.cuda.manual_seed_all(12345)
                    evaluate(model, tokenizer, gen, eos, val, 16, B, out / f'val-{step}.jsonl')
        save(model, tokenizer, out / 'final', args, args.steps)


if __name__ == '__main__': main()
