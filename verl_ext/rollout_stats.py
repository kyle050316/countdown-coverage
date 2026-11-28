"""Per-step training diagnostics from verl's rollout dumps (trainer.rollout_data_dir).

    python -m verl_ext.rollout_stats runs_verl/<run>/rollouts --out runs_verl/<run>/rollout_stats.csv

Responses are re-judged from the dumped text, so the statistics do not depend on
which reward produced them. Per step: q (accuracy), format rate, mean collision l,
J_hat = q - l/2, the fraction of groups with a repeated correct class (the only
groups where coverage and binary scores differ), distinct correct classes per group,
the unbiased within-group D_2, and mean response length in characters.
"""
import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

from verl_ext.task import judge

FIELDS = ['step', 'groups', 'B', 'q', 'format', 'collision', 'J_hat', 'collision_group_frac',
          'unique_per_group', 'D2', 'chars']


def step_stats(lines):
    groups = defaultdict(list)
    for r in lines:
        groups[r['input']].append(r)
    sizes = {len(v) for v in groups.values()}
    assert len(sizes) == 1, f'unequal group sizes {sorted(sizes)}'
    B = sizes.pop()
    total = defaultdict(float)
    for members in groups.values():
        sigs, fmts = [], []
        for r in members:
            gt = r['gts']
            fmt, ok, sig, _ = judge(r['output'], gt['numbers'], gt['target'])
            sigs.append(sig)
            fmts.append(fmt)
            total['chars'] += len(r['output'])
        counts = Counter(s for s in sigs if s is not None)
        total['q'] += sum(counts.values())
        total['format'] += sum(fmts)
        total['collision'] += sum(n * (n - 1) for n in counts.values()) / (B - 1) if B > 1 else 0.
        total['collision_group_frac'] += float(any(n > 1 for n in counts.values()))
        total['unique_per_group'] += len(counts)
        if B >= 2:
            total['D2'] += sum(1 - math.comb(B - n, 2) / math.comb(B, 2) for n in counts.values())
    G, R = len(groups), len(groups) * B
    out = {'groups': G, 'B': B}
    for key in ('q', 'format', 'collision', 'chars'):
        out[key] = total[key] / R
    for key in ('collision_group_frac', 'unique_per_group', 'D2'):
        out[key] = total[key] / G
    out['J_hat'] = out['q'] - out['collision'] / 2
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('rollout_dir')
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    files = sorted(Path(args.rollout_dir).glob('*.jsonl'), key=lambda p: int(p.stem))
    assert files, f'no rollout dumps in {args.rollout_dir}; was trainer.rollout_data_dir set?'
    rows = []
    for path in files:
        lines = [json.loads(s) for s in path.read_text().splitlines() if s]
        rows.append({'step': int(path.stem), **step_stats(lines)})
    with open(args.out, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    last = rows[-1]
    print(f'{len(rows)} steps; last step {last["step"]}: q={last["q"]:.3f} J_hat={last["J_hat"]:.3f} '
          f'collision_groups={last["collision_group_frac"]:.2f} unique/group={last["unique_per_group"]:.2f}')


if __name__ == '__main__':
    main()
