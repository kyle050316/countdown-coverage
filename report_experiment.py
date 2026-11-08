"""Recompute metrics from saved answers and export figures without a GPU."""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from core import metrics, verify

COLORS = {'binary': '#4878B8', 'coverage': '#D86743', 'initial': '#666666'}


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def check_eval(path):
    rows = read(path)
    for row in rows:
        sigs = []
        for sample in row['samples']:
            ok, sig, reason = verify(sample['text'], row['nums'], row['target'])
            if sample['reason'] == 'truncated':
                ok, sig, reason = False, None, 'truncated'
            assert reason == sample['reason'], (path, row['id'], reason)
            assert json.dumps(sig) == json.dumps(sample['signature'])
            sigs.append(sig if ok else None)
        computed = metrics(sigs)
        for key, value in computed.items():
            old = row['metrics'][key]
            assert value is None and old is None or value is not None and abs(value-old) < 1e-10
        row['metrics'] = computed
    return rows


def savefig(fig, out, name):
    fig.savefig(out / (name+'.png'), dpi=180, bbox_inches='tight')
    fig.savefig(out / (name+'.pdf'), bbox_inches='tight')
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--classes', type=Path, required=True)
    args = ap.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
    evaluations = {p.stem: check_eval(p) for p in sorted((args.root/'eval').glob('*_test.jsonl'))}
    classes = {r['id']: r['K'] for r in read(args.classes)}
    table = []
    for label, rows in evaluations.items():
        for subset, selected in [('full', rows), ('K>=2', [r for r in rows if classes[r['id']]>=2])]:
            record = {'model': label, 'subset': subset, 'problems': len(selected),
                      'samples_per_problem': selected[0]['metrics']['M']}
            for key in ('q','D2','D4','D8','D16','D32','pass16','pass32','unique'):
                record[key] = float(np.mean([r['metrics'][key] for r in selected]))
            table.append(record)
    if table:
        with (out/'summary.csv').open('w') as f:
            writer=csv.DictWriter(f, fieldnames=list(table[0])); writer.writeheader(); writer.writerows(table)
    paired = []
    for seed in (0,1,2):
        bn, cn = f'binary_s{seed}_test', f'coverage_s{seed}_test'
        if bn not in evaluations or cn not in evaluations: continue
        b={r['id']:r for r in evaluations[bn]}; c={r['id']:r for r in evaluations[cn]}
        assert set(b)==set(c)
        for subset in ('full','K>=2','common_C>=2'):
            ids=sorted(i for i in b if subset=='full' or
                       subset=='K>=2' and classes[i]>=2 or
                       subset=='common_C>=2' and min(b[i]['metrics']['C'], c[i]['metrics']['C'])>=2)
            if not ids: continue
            draws=np.random.default_rng(2026).integers(0,len(ids),(5000,len(ids)))
            for key in (('kappa',) if subset=='common_C>=2' else ('q','D16','D32','pass16')):
                diff=np.array([c[i]['metrics'][key]-b[i]['metrics'][key] for i in ids])
                lo,hi=np.quantile(diff[draws].mean(axis=1),[.025,.975])
                paired.append({'seed':seed,'subset':subset,'n':len(ids),'metric':key,
                               'coverage_minus_binary':float(diff.mean()),'ci95':[float(lo),float(hi)]})
    (out/'paired_comparisons.json').write_text(json.dumps({'note':'Paired problem bootstrap within each training seed; does not include training-seed uncertainty.','results':paired},indent=2))
    if table:
        full=[r for r in table if r['subset']=='full']
        fig,axes=plt.subplots(1,3,figsize=(13,3.8))
        for ax,key,title in zip(axes,('q','D16','D32'),('Single-sample accuracy','Distinct correct classes: D16','Distinct correct classes: D32')):
            labels=[r['model'].replace('_test','') for r in full]
            values=[r[key]*(100 if key=='q' else 1) for r in full]
            ax.bar(range(len(full)),values,color=[COLORS.get(label.split('_')[0],'#666666') for label in labels])
            ax.set_xticks(range(len(labels)),labels,rotation=35,ha='right'); ax.set_title(title)
            ax.set_ylabel('%' if key=='q' else 'Classes per problem')
        fig.suptitle('Held-out test results — each training seed shown separately')
        fig.tight_layout(); savefig(fig,out,'test_comparison')
        fig,ax=plt.subplots(figsize=(7,4.3))
        for label,rows in evaluations.items():
            budgets=[1,2,4,8,16,32]
            ax.plot(budgets,[np.mean([r['metrics'][f'D{n}'] for r in rows]) for n in budgets],
                    marker='o',label=label.replace('_test',''),color=COLORS.get(label.split('_')[0]),
                    linestyle='--' if '_s1_' in label else '-')
        ax.set(xlabel='Sampling budget N',ylabel='Expected distinct correct classes D_N',title='Correct-solution coverage on the full test set')
        ax.legend(fontsize=8); savefig(fig,out,'coverage_curve')
        comparisons=[r for r in paired if r['subset']=='full' and r['metric'] in ('D16','D32')]
        if comparisons:
            fig,ax=plt.subplots(figsize=(7,3.8))
            for j,r in enumerate(comparisons):
                mean=r['coverage_minus_binary']; lo,hi=r['ci95']
                ax.errorbar(mean,j,xerr=[[mean-lo],[hi-mean]],fmt='o',color=COLORS['coverage'])
            ax.set_yticks(range(len(comparisons)),[f"seed {r['seed']}: {r['metric']}" for r in comparisons])
            ax.axvline(0,color='gray',lw=1); ax.set(xlabel='Coverage minus GRPO baseline (95% paired problem CI)',title='Uncertainty within each training seed')
            savefig(fig,out,'paired_differences')
    fig,axes=plt.subplots(1,3,figsize=(13,3.8))
    fig2,ax2=plt.subplots(figsize=(7,4))
    histories=[]
    for path in sorted(args.root.glob('*_s[012]')):
        train=path/'train.jsonl'
        if not train.exists(): continue
        records=read(train); method=path.name.split('_')[0]
        vals=[]
        for p in path.glob('val-*.jsonl.summary.json'):
            s=json.loads(p.read_text()); s['step']=int(p.name.split('-')[1].split('.')[0]); vals.append(s)
        vals.sort(key=lambda r:r['step'])
        for ax,key in zip(axes,('q','D16','D32')):
            if vals: ax.plot([r['step'] for r in vals],[r[key]*(100 if key=='q' else 1) for r in vals],marker='o',label=path.name,color=COLORS.get(method),linestyle='--' if path.name.endswith('s1') else '-')
            ax.set(xlabel='Optimizer updates',ylabel='%' if key=='q' else 'Classes per problem',title='Validation '+key)
        # Rolling aggregation of group fractions, not a statistical interval.
        x=[r['step'] for r in records]
        smooth=[np.mean([1-r['zero_advantage'] for r in records[max(0,j-19):j+1]]) for j in range(len(records))]
        ax2.plot(x,smooth,label=path.name,color=COLORS.get(method),linestyle='--' if path.name.endswith('s1') else '-')
        histories.append({'run':path.name,'steps':len(records),'training_seconds':sum(r['seconds'] for r in records),
                          'zero_gradient_steps':sum(r['grad_norm']==0 for r in records),
                          'mean_all_wrong':float(np.mean([r['all_wrong'] for r in records])),
                          'mean_collision_group':float(np.mean([r['collision_group'] for r in records])),
                          'generated_tokens':sum(r['generated_tokens'] for r in records)})
    if histories:
        axes[0].legend(fontsize=8); fig.tight_layout(); savefig(fig,out,'validation_learning')
        ax2.set(xlabel='Optimizer updates',ylabel='Fraction of groups',title='Groups with nonzero advantage (20-step moving mean)'); ax2.legend(); savefig(fig2,out,'learning_signal')
    else: plt.close(fig); plt.close(fig2)
    (out/'training_summary.json').write_text(json.dumps(histories,indent=2))
    if 'binary_s0_test' in evaluations and 'coverage_s0_test' in evaluations:
        b={r['id']:r for r in evaluations['binary_s0_test']}; c={r['id']:r for r in evaluations['coverage_s0_test']}
        ordered=sorted(b,key=lambda i:(c[i]['metrics']['D32']-b[i]['metrics']['D32'],i))
        chosen=[('coverage_lower',ordered[0]),('coverage_higher',ordered[-1])]
        same=next((i for i in sorted(b) if c[i]['metrics']['D32']==b[i]['metrics']['D32']),None)
        if same: chosen.append(('unchanged',same))
        (out/'answer_examples.json').write_text(json.dumps([{'selection':label,'binary':b[i],'coverage':c[i]} for label,i in chosen],indent=2))
    print(json.dumps({'evaluations_verified':list(evaluations),'summary':table,'paired':paired,'training':histories},indent=2))


if __name__=='__main__': main()
