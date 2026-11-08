"""Prepare shared multi-solution SFT and an untouched final test split on CPU."""
import ast
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import random
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core import solutions, verify

SEED = 20261108
SFT_QUESTIONS = 1024
SOLUTIONS_PER_QUESTION = 2
FINAL_TEST_QUESTIONS = 256
TRAIN_PROBE_QUESTIONS = 256


def load(path):
    return [json.loads(s) for s in Path(path).read_text().splitlines() if s]


def enumerate_row(row):
    found = solutions(row['nums'], row['target'], all_classes=True)
    assert found
    for signature, answer in found.items():
        assert verify(answer, row['nums'], row['target']) == (True, signature, 'correct')
    return {**row, 'K': len(found), 'answers': list(found.values())}


def operator_family(expression):
    return tuple(sorted(type(n.op).__name__ for n in ast.walk(ast.parse(expression, mode='eval')) if isinstance(n, ast.BinOp)))


def main():
    import argparse
    import pyarrow.parquet as pq
    ap = argparse.ArgumentParser()
    ap.add_argument('--original', type=Path, required=True)
    ap.add_argument('--sources', type=Path, nargs='+', required=True)
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    original = {s: load(a.original / (s + '.jsonl')) for s in ['train', 'val', 'test']}
    excluded = {(tuple(r['nums']), r['target']) for rows in original.values() for r in rows}
    unique = {}
    for path in a.sources:
        for r in pq.read_table(path, columns=['nums', 'target']).to_pylist():
            key = (tuple(sorted(int(x) for x in r['nums'])), int(r['target']))
            if key not in excluded:
                row = {'nums': list(key[0]), 'target': key[1]}
                row['id'] = hashlib.sha256(json.dumps([row['nums'], row['target']]).encode()).hexdigest()[:20]
                unique[key] = row
    pool = [unique[k] for k in sorted(unique)]
    random.Random(SEED).shuffle(pool)
    test = pool[:FINAL_TEST_QUESTIONS]
    jobs = original['train'] + original['val'] + test
    with ProcessPoolExecutor(max_workers=4) as executor:
        solved = list(executor.map(enumerate_row, jobs, chunksize=8))
    train = solved[:len(original['train'])]
    val = solved[len(train):len(train)+len(original['val'])]
    test = solved[len(train)+len(val):]
    rng = random.Random(SEED)
    train_order = train.copy()
    rng.shuffle(train_order)
    warm_questions = train_order[:SFT_QUESTIONS]
    warm = []
    for row in warm_questions:
        candidates = row['answers'].copy()
        rng.shuffle(candidates)
        chosen = [candidates[0]]
        different_family = [v for v in candidates[1:] if operator_family(v) != operator_family(chosen[0])]
        chosen.append(different_family[0] if different_family else (candidates[1] if len(candidates)>1 else candidates[0]))
        for expr in chosen:
            warm.append({k: v for k, v in {**row, 'answer': expr}.items() if k != 'answers'})
    split_rows = {'train':train, 'val':val, 'test':test, 'train_probe':train_order[SFT_QUESTIONS:SFT_QUESTIONS+TRAIN_PROBE_QUESTIONS]}
    for name, rows in split_rows.items():
        with (a.out / (name + '.jsonl')).open('w') as f:
            for row in rows:
                # RL and evaluation get counts for stratification, never solver answers.
                f.write(json.dumps({k:v for k,v in row.items() if k!='answers'})+'\n')
    with (a.out/'warm.jsonl').open('w') as f:
        for row in warm: f.write(json.dumps(row)+'\n')
    with (a.out/'test_classes.jsonl').open('w') as f:
        for row in test: f.write(json.dumps(row)+'\n')
    ids = {s:{r['id'] for r in split_rows[s]} for s in ['train','val','test']}
    assert not(ids['train']&ids['val'] or ids['train']&ids['test'] or ids['val']&ids['test'])
    assert not({r['id'] for r in warm_questions}&{r['id'] for r in split_rows['train_probe']})
    manifest = {'seed':SEED, 'source_manifest':json.loads((a.original/'manifest.json').read_text()), 'sizes':{s:len(v) for s,v in split_rows.items()}, 'warm_questions':len(warm_questions),'warm_examples':len(warm),'solutions_per_question':2,'old_test_excluded':True,'canonical_rule':'associative/commutative + and * only; oriented - and /','train_K_counts':dict(Counter(r['K'] for r in train)), 'selection':'warm questions random, second solution prefers a different operator family; every question has exactly two examples; no model evaluation used in data preparation'}
    manifest['sha256']={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(a.out.glob('*.jsonl'))}
    (a.out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps({k:v for k,v in manifest.items() if k not in ['source_manifest','train_K_counts','sha256']},indent=2))


if __name__ == '__main__': main()
