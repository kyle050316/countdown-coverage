"""Check recorded rollouts remain sufficient to reproduce group statistics."""
import json
import unittest
import torch
from core import group_statistics, verify
from train import sample_record


class RecordTests(unittest.TestCase):
    def test_roundtrip_and_rng(self):
        row = {'id': 'example', 'nums': [1, 2, 3], 'target': 6}
        texts = ['1+2+3', '3+(2+1)', '1*2*3', '1+2-3']
        checked = [verify(t, row['nums'], row['target']) for t in texts]
        signatures = [s if ok else None for ok, s, _ in checked]
        advantages, original = group_statistics(signatures)
        group = {'texts': texts, 'signatures': signatures,
                 'reasons': [r for _, _, r in checked], 'lengths': [6]*4,
                 'A': torch.tensor(advantages, dtype=torch.float64)}
        state = torch.random.get_rng_state().clone()
        record = json.loads(json.dumps(sample_record(row, group, 1, 0, 'coverage', 0)))
        self.assertTrue(torch.equal(state, torch.random.get_rng_state()))
        reconstructed = [verify(s['text'], row['nums'], row['target'])[1]
                         for s in record['samples']]
        actual, stats = group_statistics(reconstructed)
        self.assertEqual(stats, original)
        self.assertEqual(actual, [s['advantage'] for s in record['samples']])
        self.assertEqual([s['collision'] for s in record['samples']], [1/3, 1/3, 0., 0.])


if __name__ == '__main__':
    unittest.main()
