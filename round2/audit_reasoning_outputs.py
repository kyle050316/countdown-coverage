"""Presentation-tolerant diagnostic of saved outputs, separate from strict task scores.

The heuristic selects the last standalone arithmetic line, without inspecting its
correctness. It may miss or misidentify a prose final answer; retain that caveat.
Never select the best/correct expression among all reasoning candidates.
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core import verify


def normalize(text):
    text = text.strip().strip('`$ ')
    for old in ['\\left', '\\right', '\\[', '\\]', '\\(', '\\)', '**']:
        text = text.replace(old, '')
    for old, new in [('\\times', '*'), ('\\cdot', '*'), ('\\div', '/'), ('×', '*'), ('÷', '/'), ('−', '-')]:
        text = text.replace(old, new)
    # Nested fractions are reduced inside-out. Other LaTeX commands are rejected.
    for _ in range(16):
        updated = re.sub(r'\\(?:dfrac|tfrac|frac)\s*\{([^{}]+)\}\s*\{([^{}]+)\}', r'((\1)/(\2))', text)
        if updated == text:
            break
        text = updated
    text = text.strip().rstrip('.,;: ')
    if text.count('=') == 1:
        left, right = map(str.strip, text.split('='))
        # Drop a claimed numeric RHS without using the ground truth to select it.
        if re.fullmatch(r'-?\d+(?:\.\d+)?', right):
            text = left
    return text.strip()


def extract(text):
    answers = re.findall(r'<answer>(.*?)</answer>', text, re.S)
    if len(answers) == 1 and text.count('<answer>') == 1:
        return normalize(answers[0]), 'explicit_answer'
    if text.count('<answer>'):
        return None, 'multiple_or_incomplete_answer_blocks'
    boxed = []
    for match in re.finditer(r'\\boxed\s*\{', text):
        start = match.end(); depth = 1
        for i in range(start, len(text)):
            depth += (text[i] == '{') - (text[i] == '}')
            if depth == 0:
                boxed.append(text[start:i]); break
    if boxed:
        return normalize(boxed[-1]), 'last_boxed_answer'
    candidates = []
    for line in text.splitlines():
        normalized = normalize(line)
        if re.fullmatch(r'[0-9+*/()\s-]+', normalized) and re.search(r'[+*/-]', normalized):
            candidates.append(normalized)
    return (candidates[-1], 'last_standalone_arithmetic_line') if candidates else (None, 'not_extracted')


def audit(directory):
    grouped = defaultdict(list)
    for path in directory.glob('*_raw.jsonl'):
        grouped_file(path, grouped)
    for path in directory.glob('*_warm.jsonl'):
        grouped_file(path, grouped)
    result = {}
    for name, records in grouped.items():
        n = len(records)
        result[name] = {'samples': n, 'strict_q': sum(x['strict'] for x in records) / n,
                       'presentation_tolerant_q': sum(x['correct'] for x in records) / n,
                       'reasons': dict(Counter(x['reason'] for x in records)),
                       'extraction': dict(Counter(x['extraction'] for x in records)),
                       'rescued_examples': [x for x in records if x['correct'] and not x['strict']][:3]}
    return {'caveat': __doc__, 'cells': result}


def grouped_file(path, grouped):
    for line in path.read_text().splitlines():
        row = json.loads(line)
        for sample in row['samples']:
            expression, kind = extract(sample['text'])
            ok, _, reason = verify(expression, row['nums'], row['target']) if expression else (False, None, 'not_extracted')
            if sample['reason'] == 'truncated':
                ok, reason = False, 'truncated'
            grouped[row['model'] + '/' + row['mode']].append({'strict': sample['correct'],
                'correct': ok, 'reason': reason, 'extraction': kind, 'expression': expression,
                'nums': row['nums'], 'target': row['target']})


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('directory', type=Path); a = p.parse_args()
    result = audit(a.directory)
    (a.directory / 'presentation_audit.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))
