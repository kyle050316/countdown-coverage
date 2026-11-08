"""Download pinned data, deduplicate by (sorted nums, target), create fixed splits."""
import argparse
import hashlib
import json
import random
from collections import Counter
from pathlib import Path
from core import solutions, verify

SOURCES = {
    'easy': ('gaijingchu/countdown-4-10-50', '6803d9f440935a27cc707e72422115feb8489efb'),
    'original': ('Jiayi-Pan/Countdown-Tasks-3to4', '408f70d177020686d34a56bba5952feb45aaaee4'),
}
SPLIT_SEED = 2026
SIZES = {'train': 2048, 'val': 128, 'test': 256}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--source', choices=SOURCES, default='easy')
    ap.add_argument('--out', default='data')
    ap.add_argument('--local', nargs='+', help='Optional local parquet files instead of downloading')
    args = ap.parse_args()
    repo, revision = SOURCES[args.source]
    if args.local:
        import pyarrow.parquet as pq
        parts = [pq.read_table(p, columns=['nums', 'target']).to_pylist() for p in args.local]
    else:
        from datasets import load_dataset
        ds = load_dataset(repo, revision=revision)
        parts = [list(ds[k].select_columns(['nums', 'target'])) for k in sorted(ds)]
    unique = {}
    for rows in parts:
        for r in rows:
            nums, target = tuple(sorted(map(int, r['nums']))), int(r['target'])
            unique[(nums, target)] = {'nums': list(nums), 'target': target}
    rows = [unique[k] for k in sorted(unique)]
    random.Random(SPLIT_SEED).shuffle(rows)
    # Selection is fixed before any policy is evaluated. Fail visibly on unsolvable data.
    rows = rows[:sum(SIZES.values())]
    assert len(rows) == sum(SIZES.values())
    for r in rows:
        r['id'] = hashlib.sha256(json.dumps([r['nums'], r['target']]).encode()).hexdigest()[:20]
        witness = solutions(r['nums'], r['target'])
        if witness is None:
            raise ValueError(f'Unsolvable selected problem: {r}; audit source before resplitting')
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    start = 0
    split_ids = {}
    for split, count in SIZES.items():
        selected = rows[start:start + count]
        start += count
        split_ids[split] = {r['id'] for r in selected}
        with (out / f'{split}.jsonl').open('w') as f:
            for r in selected: f.write(json.dumps(r) + '\n')
    assert not (split_ids['train'] & split_ids['test'] or split_ids['train'] & split_ids['val'] or split_ids['val'] & split_ids['test'])
    with (out / 'warm.jsonl').open('w') as f:
        for r in rows[:256]:
            answer = solutions(r['nums'], r['target'])
            assert verify(answer, r['nums'], r['target'])[0]
            f.write(json.dumps({**r, 'answer': answer}) + '\n')
    manifest = {'repo': repo, 'revision': revision, 'split_seed': SPLIT_SEED,
                'raw_rows': sum(map(len, parts)), 'unique_problems': len(unique),
                'sizes': SIZES, 'selected_num_counts': dict(Counter(len(r['nums']) for r in rows)),
                'rule': 'all leaves exactly once; rational and negative intermediates allowed'}
    for p in out.glob('*.jsonl'):
        manifest[p.name + '_sha256'] = hashlib.sha256(p.read_bytes()).hexdigest()
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest, indent=2))


if __name__ == '__main__': main()
