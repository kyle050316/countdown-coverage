"""Held-out class enumeration and paired problem-bootstrap comparison."""
import argparse
import json
from pathlib import Path
import numpy as np
from core import solutions

BOOTSTRAPS = 5000


def read(path):
    return [json.loads(s) for s in Path(path).read_text().splitlines() if s]


def add_class_normalized(groups, ids, classes):
    """Per-problem coverage relative to what the fixed enumerator says is attainable.

    coverN = D_N / min(K, N): expected fraction of the attainable distinct classes in N draws.
    found_frac = unique / K: fraction of all enumerated classes seen among the M samples.
    """
    for g in groups:
        for i in ids:
            m, K = g[i]['metrics'], classes[i]
            for N in (16, 32):
                if f'D{N}' in m: m[f'cover{N}'] = m[f'D{N}']/min(K, N)
            if 'unique' in m: m['found_frac'] = m['unique']/K


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['enumerate','compare'])
    ap.add_argument('--data', default='data/test.jsonl')
    ap.add_argument('--out', required=True)
    ap.add_argument('--files', nargs='+', help='Evaluation JSONL files, one per method, same seed')
    ap.add_argument('--classes', help='Output from enumerate')
    args = ap.parse_args()
    if args.mode == 'enumerate':
        result = []
        for r in read(args.data):
            found = solutions(r['nums'],r['target'],all_classes=True)
            result.append({**r,'K':len(found),'classes':[{'signature':s,'expression':e} for s,e in found.items()]})
        Path(args.out).write_text('\n'.join(json.dumps(r) for r in result)+'\n')
        print('K>=2:',sum(r['K']>=2 for r in result),'/',len(result))
        return
    assert args.files and len(args.files)>=2
    groups = [{r['id']:r for r in read(f)} for f in args.files]
    ids = sorted(groups[0])
    assert all(set(g)==set(ids) for g in groups), 'Methods must use exactly the same held-out problems'
    assert len({r['metrics']['M'] for g in groups for r in g.values()})==1
    classes = {r['id']:r['K'] for r in read(args.classes)} if args.classes else None
    if classes: assert set(ids)<=set(classes)
    subsets = {'full':ids}
    if classes:
        add_class_normalized(groups, ids, classes)
        subsets['K>=2']=[i for i in ids if classes[i]>=2]
    common = [i for i in ids if all(g[i]['metrics']['C']>=2 for g in groups)]
    subsets['common_C>=2']=common
    if classes:  # added after the v1 subsets so their bootstrap draws stay identical
        # Fixed strata (cut points declared before any verl run; 7 = test-set median K).
        subsets['K=1']=[i for i in ids if classes[i]==1]
        subsets['K=2-7']=[i for i in ids if 2<=classes[i]<=7]
        subsets['K>=8']=[i for i in ids if classes[i]>=8]
    rng = np.random.default_rng(2026)
    output = {'files':args.files,'reference':args.files[0],
              'note':'CIs resample problems within ONE seed, not independent training runs',
              'common_fraction':len(common)/len(ids),'subsets':{}}
    for label, selected in subsets.items():
        if not selected: continue
        keys = ['kappa'] if label=='common_C>=2' else ['q','D2','D16','D32','pass16','pass32','unique',
                'cover16','cover32','found_frac','length','invalid','truncated']
        draws = rng.integers(0,len(selected),(BOOTSTRAPS,len(selected)))
        result = {'n':len(selected),'methods':[]}
        for method,g in enumerate(groups):
            values = {}
            for key in keys:
                if key not in g[selected[0]]['metrics']: continue
                a = np.array([g[i]['metrics'][key] for i in selected],dtype=float)
                b = np.array([groups[0][i]['metrics'][key] for i in selected],dtype=float)
                diff = a-b
                ci = np.quantile(diff[draws].mean(axis=1),[.025,.975])
                values[key]={'mean':float(a.mean()),'delta':float(diff.mean()),'delta_ci95':ci.tolist()}
            result['methods'].append({'file':args.files[method],'metrics':values})
        output['subsets'][label]=result
    Path(args.out).write_text(json.dumps(output,indent=2))
    print(json.dumps(output,indent=2))


if __name__ == '__main__': main()
