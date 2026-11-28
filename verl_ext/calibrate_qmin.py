"""Accuracy target q_min for the adaptive balance reward, from a finished binary run.

    python -m verl_ext.calibrate_qmin runs_verl/qwen25_3b_grpo_binary_s0/reward_log.jsonl

Same rule as round2: q_ref = max(initial training accuracy, final binary training accuracy),
q_min = q_ref - min(0.02, 0.1 * q_ref). Training accuracy is the rollout accuracy logged by
the reward function; "initial" is the mean of the first --first steps (the policy has barely
moved) and "final" the mean of the last --last steps. Declare q_min before the adaptive run.
"""
import argparse
import json
from pathlib import Path


def calibrate(records, first=5, last=50):
    train = [r['q'] for r in records if r.get('kind') == 'train']
    if len(train) < first + last:
        raise ValueError(f'only {len(train)} training steps logged; need at least {first + last}')
    initial, final = sum(train[:first]) / first, sum(train[-last:]) / last
    qref = max(initial, final)
    return {'q_initial': initial, 'q_binary_final': final, 'q_ref': qref, 'q_min': qref - min(.02, .1 * qref),
            'steps': len(train), 'first': first, 'last': last,
            'rule': 'q_ref = max(initial, final binary training accuracy); q_min = q_ref - min(0.02, 0.1 q_ref)'}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('reward_log')
    ap.add_argument('--first', type=int, default=5)
    ap.add_argument('--last', type=int, default=50)
    args = ap.parse_args()
    records = [json.loads(s) for s in Path(args.reward_log).read_text().splitlines() if s]
    print(json.dumps(calibrate(records, args.first, args.last), indent=2))


if __name__ == '__main__':
    main()
