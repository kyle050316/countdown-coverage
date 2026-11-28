"""Convert the fixed data/*.jsonl splits into verl's RL parquet format.

    python -m verl_ext.make_parquet --data data --out data_verl

Columns follow verl's examples/data_preprocess: data_source, prompt (chat messages),
ability, reward_model{style, ground_truth}, extra_info. extra_info.id is the fixed
problem id that the group-aware reward uses to rebuild verl's response groups.
The same files serve every model; model-specific chat options are passed to verl.
"""
import argparse
import hashlib
import json
from pathlib import Path

from verl_ext.task import DATA_SOURCE, build_messages

SPLITS = ('train', 'val', 'test')


def to_records(rows, split):
    return [{'data_source': DATA_SOURCE,
             'prompt': build_messages(r['nums'], r['target']),
             'ability': 'math',
             'reward_model': {'style': 'rule',
                              'ground_truth': {'numbers': [int(x) for x in r['nums']], 'target': int(r['target'])}},
             'extra_info': {'id': r['id'], 'split': split, 'index': i}}
            for i, r in enumerate(rows)]


def main():
    import pandas as pd
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='data')
    ap.add_argument('--out', default='data_verl')
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    manifest = {'data_source': DATA_SOURCE, 'splits': {}}
    for split in SPLITS:
        src = Path(args.data) / f'{split}.jsonl'
        rows = [json.loads(s) for s in src.read_text().splitlines() if s]
        ids = [r['id'] for r in rows]
        assert len(ids) == len(set(ids)), f'duplicate problem ids in {src}'
        path = out / f'{split}.parquet'
        pd.DataFrame(to_records(rows, split)).to_parquet(path, index=False)
        manifest['splits'][split] = {'rows': len(rows),
                                     'source_sha256': hashlib.sha256(src.read_bytes()).hexdigest()}
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest, indent=2))


if __name__ == '__main__':
    main()
