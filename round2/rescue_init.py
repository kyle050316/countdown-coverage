"""Bounded initialization rescue after the initial capability gate failed."""
import json
from pathlib import Path
import shutil
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from run_experiment import ROOT, DATA, load, dump, state, run, evaluation

RESCUE_DEADLINE=1794154387  # 16:13:07 UTC, 90 minutes after the overall start.


def main():
    original=load(ROOT/'preparation.json')
    meta=load(ROOT/'model.json')
    dump(ROOT/'preparation_1p5_original.json',original)
    dump(ROOT/'model_1p5.json',meta)
    candidates=[{'name':'1p5_epoch_1','adapter':original['adapter'],'model':meta,'validation':original['validation']}]
    for epoch in [2,3]:
        adapter=ROOT/'runs/shared_warm'/f'epoch_{epoch}'
        score=evaluation(f'warm_epoch{epoch}_val_full',adapter,'val',128,32)
        candidates.append({'name':f'1p5_epoch_{epoch}','adapter':str(adapter),'model':meta,'validation':score})
    gate=[c for c in candidates if c['validation']['q']>=.05 and c['validation']['multi_class_questions']>=8 and c['validation']['invalid']<=.15]
    if not gate:
        model3=ROOT/'alternative_3b/model.json'
        while not model3.exists() and time.time()<RESCUE_DEADLINE-1500:
            state('waiting_for_3b_rescue_model',seconds_until_rescue_deadline=RESCUE_DEADLINE-time.time());time.sleep(15)
        if model3.exists() and time.time()<RESCUE_DEADLINE-1200:
            meta3=load(model3);dump(ROOT/'model.json',meta3)
            evaluation('base_3b_val',None,'val',32,16)
            warm=ROOT/'runs/shared_warm_3b'
            run('shared_warm_3b',['warm','--file',str(DATA/'warm.jsonl'),'--val-file',str(DATA/'val.jsonl'),
                '--out',str(warm),'--epochs','2','--lr','0.0001','--sft-batch','16','--micro','4',
                '--val-limit','32','--val-samples','16','--seed','20261108'],timeout=max(60,RESCUE_DEADLINE-time.time()-600))
            for epoch in [1,2]:
                adapter=warm/f'epoch_{epoch}'
                score=evaluation(f'warm_3b_epoch{epoch}_val_full',adapter,'val',128,32)
                candidates.append({'name':f'3b_epoch_{epoch}','adapter':str(adapter),'model':meta3,'validation':score})
    dump(ROOT/'initialization_candidates.json',candidates)
    gate=[c for c in candidates if c['validation']['q']>=.05 and c['validation']['multi_class_questions']>=8 and c['validation']['invalid']<=.15]
    pool=gate if gate else candidates
    best=max(pool,key=lambda c:(c['validation']['D8'],c['validation']['q']))
    dump(ROOT/'model.json',best['model'])
    decision={**original,'adapter':best['adapter'],'validation':best['validation'],'model':best['model'],
              'selected_epoch':int(best['name'].rsplit('_',1)[-1]),'warm_candidates':candidates,
              'base_val':load(ROOT/'eval/base_3b_val.jsonl.summary.json') if best['name'].startswith('3b_') else original['base_val'],
              'train_probe':None,'train_calibration':None,
              'selected_initialization':best['name'],'selection_rule':'full 128-question validation; prefer candidates meeting q>=.05, invalid<=.15 and >=8 multi-class questions; choose highest D8 within eligible candidates',
              'suggested_gate':bool(gate)}
    dump(ROOT/'preparation.json',decision)
    if not gate:
        state('initialization_still_insufficient',selected=best['name'],validation=best['validation'],main_matrix_approved=False)
        return
    decision['train_probe']=evaluation('selected_train_probe',best['adapter'],'train_probe',128,32)
    decision['train_calibration']=evaluation('selected_train_calibration',best['adapter'],'train_calibration',128,16)
    dump(ROOT/'preparation.json',decision)
    for method in ['binary','adaptive']:
        label=f'pilot_selected_{method}'
        run(label,['train','--init',best['adapter'],'--file',str(DATA/'train.jsonl'),'--val-file',str(DATA/'val.jsonl'),
            '--out',str(ROOT/'runs'/label),'--method',method,'--steps','25','--val-every','25',
            '--val-limit','32','--val-samples','16','--save-every','25','--lr','0.000003','--seed','30',
            '--qmin',str(.9*decision['train_calibration']['q'])])
    state('pilots_complete_needs_review',selected=best['name'],validation=best['validation'])


if __name__=='__main__':
    try:main()
    except Exception as e:
        state('error',phase='initialization_rescue',error_type=type(e).__name__,message=str(e));raise
