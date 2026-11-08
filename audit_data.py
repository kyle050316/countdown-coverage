"""Reproduce source-file structure, duplication, and overlap audit on CPU."""
import json
from collections import Counter
from datasets import load_dataset
from prepare import SOURCES


def main():
    result, source_keys = {}, {}
    for alias, (repo, revision) in SOURCES.items():
        data = load_dataset(repo, revision=revision)
        keys, report = {}, {'repo': repo, 'revision': revision, 'splits': {}}
        for split, ds in data.items():
            rows = list(ds.select_columns(['nums', 'target']))
            count = Counter((tuple(sorted(r['nums'])), r['target']) for r in rows)
            keys[split] = set(count)
            entry = {'rows': len(rows), 'unique': len(count),
                'duplicate_rows': len(rows)-len(count), 'max_multiplicity': max(count.values()),
                'number_counts': dict(Counter(len(r['nums']) for r in rows)),
                'number_range': [min(min(r['nums']) for r in rows), max(max(r['nums']) for r in rows)],
                'target_range': [min(r['target'] for r in rows), max(r['target'] for r in rows)],
                'features': str(ds.features), 'example': ds[0]}
            if 'reward_model' in ds.column_names:
                entry['ground_truth_mismatches'] = sum(
                    r['nums'] != r['reward_model']['ground_truth']['numbers'] or
                    r['target'] != r['reward_model']['ground_truth']['target'] for r in ds)
            report['splits'][split] = entry
        if 'train' in keys and 'test' in keys:
            report['overlapping_unique_test_problems'] = len(keys['train'] & keys['test'])
        source_keys[alias] = set.union(*keys.values())
        report['union_unique_problems'] = len(source_keys[alias])
        result[alias] = report
    result['cross_source_overlap'] = len(source_keys['easy'] & source_keys['original'])
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__': main()
