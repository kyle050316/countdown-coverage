"""Sequential, immutable-per-launch experiment controller; budget guarded separately."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import statistics
import subprocess
import sys
import time

ROOT=Path('/workspace/countdown-round2-20261108')
PYTHON='/workspace/countdown-coverage/.venv/bin/python'
CODE=ROOT/'code/round2'
DATA=CODE/'data'
TRAIN=CODE/'train_v2.py'
WORK_DEADLINE=1794177187  # Ten minutes before the independent platform Stop.


def load(path):return json.loads(Path(path).read_text())


def dump(path, obj):
    temporary=Path(str(path)+'.tmp')
    temporary.write_text(json.dumps(obj,indent=2)+'\n');temporary.replace(path)


def state(stage, **extra):
    value={'stage':stage,'time':time.time(),'remaining_seconds':WORK_DEADLINE-time.time(),**extra}
    dump(ROOT/'status.json',value);print(json.dumps(value),flush=True)


def run(label, arguments, timeout=None):
    if time.time()>=WORK_DEADLINE or (ROOT/'STOP_REQUESTED').exists():raise RuntimeError('Budget exhausted')
    state(label,command=arguments)
    model=load(ROOT/'model.json')['path']
    cmd=[PYTHON,'-u',str(TRAIN),*arguments,'--root',str(ROOT),'--model-path',model,'--deadline',str(WORK_DEADLINE)]
    env={**os.environ,'HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1','TOKENIZERS_PARALLELISM':'false','OMP_NUM_THREADS':'8'}
    with (ROOT/'logs'/f'{label}.log').open('x') as log:
        proc=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,env=env)
        dump(ROOT/'active_process.json',{'pid':proc.pid,'label':label,'command':cmd,'started':time.time()})
        try:code=proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            proc.terminate()
            try:proc.wait(timeout=90)
            except subprocess.TimeoutExpired:proc.kill();proc.wait()
            raise RuntimeError(label+' exceeded phase time limit')
    (ROOT/'logs'/f'{label}.exit').write_text(str(code)+'\n')
    if code:raise RuntimeError(label+' exited '+str(code))


def evaluation(label, adapter, split, limit=0, samples=16, seed=12345):
    out=ROOT/'eval'/f'{label}.jsonl'
    args=['eval','--file',str(DATA/f'{split}.jsonl'),'--out',str(out),'--samples',str(samples),'--responses','16','--seed',str(seed)]
    if adapter:args+=['--init',str(adapter)]
    if limit:args+=['--limit',str(limit)]
    run(label,args)
    result=load(str(out)+'.summary.json')
    if not result['complete']:raise RuntimeError('Incomplete evaluation '+label)
    return result


def prepare():
    while not (ROOT/'model.json').exists():
        if time.time()>1794154387:raise RuntimeError('Model not available within setup window')
        state('waiting_for_verified_model');time.sleep(15)
    dump(ROOT/'code_hashes.json',{str(p.relative_to(ROOT/'code')):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((ROOT/'code').rglob('*.py'))})
    # Uniform train calibration is separate from the SFT-disjoint capability probe.
    train=[json.loads(s) for s in (DATA/'train.jsonl').read_text().splitlines()]
    calibration=random.Random(20261109).sample(train,128)
    (DATA/'train_calibration.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in calibration))
    initial=evaluation('base_val',None,'val',32,16)
    out=ROOT/'runs/shared_warm'
    run('shared_warm',['warm','--file',str(DATA/'warm.jsonl'),'--val-file',str(DATA/'val.jsonl'),
        '--out',str(out),'--epochs','3','--lr','0.0001','--sft-batch','16','--micro','4','--val-limit','32','--val-samples','16','--seed','20261108'],timeout=4200)
    candidates=[]
    for epoch in range(1,4):
        p=out/f'val_epoch_{epoch}.jsonl.summary.json'
        if p.exists() and load(p)['complete']:candidates.append((epoch,load(p)))
    if not candidates:raise RuntimeError('No completed warm checkpoint validation')
    # Select only the common initialization using validation, before any RL arm.
    max_q=max(s['q'] for _,s in candidates)
    eligible=[(epoch,s) for epoch,s in candidates if s['q']>=max_q-.02]
    epoch,best=max(eligible,key=lambda item:(item[1]['D8'],item[1]['q'],-item[0]))
    adapter=out/f'epoch_{epoch}'
    probe=evaluation('warm_train_probe',adapter,'train_probe',128,32)
    calibration=evaluation('warm_train_calibration',adapter,'train_calibration',128,16)
    validation=evaluation('warm_val_full',adapter,'val',128,32)
    decision={'adapter':str(adapter),'base_val':initial,'warm_candidates':candidates,'selected_epoch':epoch,
              'train_probe':probe,'train_calibration':calibration,'validation':validation,
              'selection_rule':'highest D8 among common SFT checkpoints within 2 percentage points of best validation q',
              'suggested_gate':validation['q']>=.05 and validation['invalid']<=.15 and validation['multi_class_questions']>=8}
    dump(ROOT/'preparation.json',decision)
    state('preparation_complete_needs_review',**decision)


def pilot():
    preparation=load(ROOT/'preparation.json')
    adapter=preparation['adapter']
    for method in ['binary','adaptive']:
        out=ROOT/'runs'/f'pilot_{method}'
        run(f'pilot_{method}',['train','--init',adapter,'--file',str(DATA/'train.jsonl'),
            '--val-file',str(DATA/'val.jsonl'),'--out',str(out),'--method',method,'--steps','25',
            '--val-every','25','--val-limit','32','--val-samples','16','--save-every','25',
            '--lr','0.000003','--seed','30','--qmin',str(.9*preparation['train_calibration']['q'])])
    state('pilots_complete_needs_review')


def compare():
    protocol=load(ROOT/'protocol_locked.json')
    if protocol['work_deadline']!=WORK_DEADLINE:raise RuntimeError('Unexpected budget')
    adapter=protocol['adapter']
    training_file=Path(protocol.get('training_file',str(DATA/'train.jsonl')))
    qref_results=[]
    completed=[]
    initial_train=load(ROOT/'preparation.json')['train_calibration']['q']
    qmin=None
    for method,seed in protocol['matrix']:
        if method=='adaptive' and qmin is None:raise RuntimeError('Correctness reference not yet calibrated')
        label=f'{method}_s{seed}'
        out=ROOT/'runs'/label
        run(label,['train','--init',adapter,'--file',str(training_file),'--val-file',str(DATA/'val.jsonl'),
            '--out',str(out),'--method',method,'--seed',str(seed),'--steps',str(protocol['steps']),
            '--lr',str(protocol['lr']),'--responses',str(protocol['responses']),'--prompts',str(protocol['prompts']),
            '--target-n','8','--val-every',str(protocol['val_every']),'--val-limit','32','--val-samples','16',
            '--save-every','50','--qmin',str(qmin or 0.)])
        if not load(out/'completed.json')['complete']:raise RuntimeError('Incomplete run '+label)
        completed.append(label)
        dump(ROOT/'training_completed.json',completed)
        if method=='binary':
            reference=evaluation(label+'_train_calibration',out/'final','train_calibration',128,16,seed+11000)
            qref_results.append(reference['q'])
            if len(qref_results)==sum(m=='binary' for m,_ in protocol['matrix']):
                qref=max(initial_train,statistics.mean(qref_results))
                qmin=qref-min(.02,.1*qref)
                dump(ROOT/'constraint.json',{'qref':qref,'qmin':qmin,'baseline_training_q':qref_results,'initial_training_q':initial_train,
                     'rule':'qref=max(shared initialization, mean correctness baseline) on fixed uniform train calibration; qmin=qref-min(.02,.1*qref)',
                     'lambda_initial':1,'lambda_cap':5,'lambda_rate':.05,'ema_decay':.9})
    # Final test is first accessed after all run configurations have been locked.
    evaluation('initial_test',adapter,'test',protocol['test_questions'],protocol['test_samples'],1000)
    for method,seed in protocol['matrix']:
        label=f'{method}_s{seed}'
        evaluation(label+'_test',ROOT/'runs'/label/'final','test',protocol['test_questions'],protocol['test_samples'],1000+seed)
    state('complete_ready_for_backup',completed=completed)
    (ROOT/'GPU_COMPLETE').write_text(str(time.time())+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('phase',choices=['prepare','pilot','compare']);args=parser.parse_args()
    try:
        {'prepare':prepare,'pilot':pilot,'compare':compare}[args.phase]()
    except Exception as e:
        state('error',phase=args.phase,error_type=type(e).__name__,message=str(e))
        raise
