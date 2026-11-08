"""CPU-only summaries of the saved inference calibration; never changes its scores."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core import verify
from capability_calibration import boxes
from audit_reasoning_outputs import normalize

BOOTSTRAPS = 5000  # Resample questions, not correlated outputs within a question.
SEED = 2026110822


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def wilson(correct, total):
    z = 1.95996398454
    q = correct / total
    center = (q + z*z/(2*total)) / (1 + z*z/total)
    half = z*(q*(1-q)/total + z*z/(4*total*total))**.5/(1+z*z/total)
    return [center-half, center+half]


def supplemental_expression(text):
    """Last boxed or standalone arithmetic answer; never search for a correct one."""
    submitted = boxes(text)
    if submitted:
        candidates = submitted[-1:]
        kind = 'last_boxed'
    else:
        candidates = []
        for line in text.splitlines():
            if '**' in line or '//' in line:
                continue
            expression = normalize(line)
            if re.fullmatch(r'[0-9+*/()\s-]+', expression) and re.search(r'[+*/-]', expression):
                candidates.append(line)
        kind = 'last_standalone_arithmetic_line'
    if not candidates:
        return None, 'not_extracted'
    candidate = candidates[-1]
    if '**' in candidate or '//' in candidate:
        return None, 'unsupported_operator'
    return normalize(candidate), kind


def mean_correct(row):
    return sum(s['correct'] for s in row['samples']) / len(row['samples'])


def paired_difference(left, right):
    a, b = {r['id']: mean_correct(r) for r in left}, {r['id']: mean_correct(r) for r in right}
    assert a.keys() == b.keys()
    differences = [b[k]-a[k] for k in a]
    rng = random.Random(SEED)
    boot = sorted(sum(rng.choices(differences, k=len(differences))) / len(differences)
                  for _ in range(BOOTSTRAPS))
    return dict(questions=len(differences), mean_q_difference=sum(differences)/len(differences),
                question_bootstrap_95_interval=[boot[int(.025*BOOTSTRAPS)], boot[int(.975*BOOTSTRAPS)]])


def analyze(directory):
    cells, raw, supplemental = {}, {}, {}
    for path in sorted(directory.glob('*.jsonl')):
        if not path.name.startswith(('gsm_', 'dev_', 'confirm_')):
            continue
        records = rows(path)
        if not records:
            continue
        name = path.stem
        raw[name] = records
        samples = [s for row in records for s in row['samples']]
        n, correct = len(samples), sum(s['correct'] for s in samples)
        seconds = sum(r['generation_seconds'] for r in records)
        cells[name] = dict(questions=len(records), samples=n, correct=correct, q=correct/n,
            pass_any=sum(any(s['correct'] for s in r['samples']) for r in records)/len(records),
            reasons=dict(Counter(s['reason'] for s in samples)),
            generation_seconds=seconds, seconds_per_question=seconds/len(records),
            mean_generated_tokens=sum(s['tokens'] for s in samples)/n)
        if name.startswith('gsm_'):
            cells[name]['wilson_95_interval'] = wilson(correct, n)
            cells[name]['extraction'] = dict(Counter(s['extraction'] for s in samples))
            continue
        if records[0]['config']['prompt'] == 'legacy':
            strict = [verify(s['text'], r['question']['nums'], r['question']['target'])
                      for r in records for s in r['samples']]
            cells[name]['unchanged_main_verifier_q'] = sum(x[0] for x in strict)/len(strict)
            cells[name]['unchanged_main_verifier_reasons'] = dict(Counter(x[2] for x in strict))
        audited = []
        for row in records:
            for sample in row['samples']:
                expression, kind = supplemental_expression(sample['text'])
                ok, _, reason = verify(expression, row['question']['nums'], row['question']['target']) if expression else (False, None, 'not_extracted')
                if not sample['terminated']:
                    ok, reason = False, 'truncated'
                audited.append(dict(id=row['id'], expression=expression, correct=ok,
                    original_correct=sample['correct'], reason=reason, extraction=kind))
        supplemental[name] = dict(correct=sum(x['correct'] for x in audited), samples=n,
            reasons=dict(Counter(x['reason'] for x in audited)),
            rescued=[x for x in audited if x['correct'] and not x['original_correct']])
    comparisons = {}
    for name, records in raw.items():
        if name.startswith('confirm_raw_'):
            other = name.replace('confirm_raw_', 'confirm_warm_', 1)
            if other in raw and len(records) == len(raw[other]) == 32:
                comparisons[other+' minus '+name] = paired_difference(records, raw[other])
    for model in ['raw', 'warm']:
        baseline = f'confirm_{model}_legacy_explore'
        if baseline in raw and len(raw[baseline]) == 32:
            for name, records in raw.items():
                if name.startswith(f'confirm_{model}_') and name != baseline and len(records) == 32:
                    comparisons[name+' minus '+baseline] = paired_difference(raw[baseline], records)
    state = {}
    for name in ['selection', 'completed', 'resumed', 'exit']:
        path = directory / (name+'.json')
        if path.exists():
            state[name] = json.loads(path.read_text())
    manifest = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in directory.glob('*.jsonl')}
    return dict(cells=cells, paired_confirmation=comparisons, state=state, raw_sha256=manifest,
        supplemental_format_audit=supplemental,
        caveats=['Small, exploratory calibration; not an exact replication of official GSM8K results.',
                 'Countdown settings selected on 16 development questions and confirmed on separate 32 validation questions.',
                 'Greedy correctness is distinct from stochastic RL rollout correctness.',
                 'Supplemental extraction is post-hoc and heuristic; original scores and running main experiment are unchanged.',
                 'Bootstrap intervals resample questions and remain uncertain with only 32 questions.'])


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('directory', type=Path)
    a = p.parse_args()
    result = analyze(a.directory)
    (a.directory/'review.json').write_text(json.dumps(result, indent=2, ensure_ascii=False)+'\n')
    print(json.dumps(dict(cells=result['cells'], paired_confirmation=result['paired_confirmation'], state=result['state']), indent=2))
