"""CPU-only round-trip audit of the completed, fixed comparison matrix."""
import argparse
import gzip
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from core import group_statistics, verify


def read(path):
    return [json.loads(s) for s in path.read_text().splitlines() if s]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    report, orders, configs = [], {}, {}
    for seed in (0, 1, 2):
        for method in ('binary', 'coverage'):
            name = f'{method}_s{seed}'
            path = args.root / name
            records = read(path / 'train.jsonl')
            assert [r['step'] for r in records] == list(range(1, 301)), name
            config = json.loads((path / 'config.json').read_text())
            configs[name] = {k: v for k, v in config.items() if k not in ('method', 'seed', 'out')}
            assert config['method'] == method and config['seed'] == seed
            by_step = defaultdict(list)
            order = []
            answers = 0
            with gzip.open(path / 'samples.jsonl.gz', 'rt') as f:
                for line in f:
                    row = json.loads(line)
                    assert row['method'] == method and row['seed'] == seed
                    assert len(row['samples']) == 8
                    order.append((row['step'], row['group_index'], row['id']))
                    sigs = []
                    for sample in row['samples']:
                        ok, sig, reason = verify(sample['text'], row['nums'], row['target'])
                        if sample['truncated']:
                            ok, sig, reason = False, None, 'truncated'
                        assert ok == sample['correct'] and reason == sample['reason'], (name, row['step'])
                        assert json.dumps(sig) == json.dumps(sample['signature'])
                        sigs.append(sig)
                    advantages, stats = group_statistics(sigs, method)
                    counts = Counter(s for s in sigs if s is not None)
                    for sample, sig, advantage in zip(row['samples'], sigs, advantages):
                        assert abs(sample['advantage'] - advantage) < 1e-6
                        collision = (counts[sig] - 1) / 7 if sig is not None else 0.
                        assert abs(sample['collision'] - collision) < 1e-7
                    stats['collision_group'] = float(any(n >= 2 for n in counts.values()))
                    stats['multi_correct_class_group'] = float(len(counts) >= 2)
                    by_step[row['step']].append(stats)
                    answers += len(sigs)
            assert len(order) == 2400 and len(set(order)) == 2400
            assert [(s, g) for s, g, _ in order] == [(s, g) for s in range(1, 301) for g in range(8)]
            for record in records:
                group = by_step[record['step']]
                assert len(group) == 8
                for key in group[0]:
                    assert abs(record[key] - sum(g[key] for g in group) / 8) < 1e-9, (name, key)
                for key in ('loss', 'grad_norm', 'parameter_update_norm', 'seconds'):
                    assert math.isfinite(record[key]), (name, key)
                assert record['optimizer_steps'] == record['step']
            assert any(r['parameter_update_norm'] > 0 for r in records), name
            orders[name] = order
            report.append({'run': name, 'updates': len(records), 'groups_verified': len(order),
                           'answers_verified': answers, 'parameter_change_steps': sum(r['parameter_update_norm'] > 0 for r in records)})
        assert orders[f'binary_s{seed}'] == orders[f'coverage_s{seed}'], f'Problem order differs for seed {seed}'
    assert all(c == configs['binary_s0'] for c in configs.values()), 'Training configuration mismatch'
    result = {'status': 'passed', 'identical_problem_order_within_seed': True,
              'identical_common_training_configuration': True, 'runs': report}
    args.out.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
