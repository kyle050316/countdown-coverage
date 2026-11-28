"""CPU tests for the verl integration (no verl, GPU or model weights needed).

    python -m unittest -v test_verl_ext
"""
import itertools
import math
import random
import unittest
from collections import Counter

from core import group_statistics, metrics
from verl_ext.countdown_reward import (binary_reward, correctness_terms, coverage_reward,
                                       invfreq_reward, passk2_reward, score_batch)
from verl_ext.task import build_messages, extract_answer, judge

NUMS, TARGET = [1, 2, 3, 4], 24


def call(fn, texts, ids, **kw):
    """Mimic verl v0.6.1 BatchRewardManager.verify: interleaved groups, shared extra_info dicts."""
    infos = {i: {'id': i, 'split': 'train', 'index': 0} for i in ids}
    extra = [infos[i] for i in ids]
    for e in extra:
        e['rollout_reward_scores'] = {}
    gts = [{'numbers': list(NUMS), 'target': TARGET} for _ in texts]
    return fn(data_sources=['countdown_coverage'] * len(texts), solution_strs=texts,
              ground_truths=gts, extra_infos=extra, **kw)


A = '<think>x</think> <answer>(1+2+3)*4</answer>'      # class a
B_ = '<answer>4*(3+(2+1))</answer>'                     # class a (commutativity/associativity)
C = '<answer>1*2*3*4</answer>'                          # class b
D = '<answer>(4+2)*(3+1)</answer>'                      # class c
WRONG = '<answer>1+2+3+4</answer>'                      # tag, wrong value
NOTAG = 'the answer is 24'


class TaskTests(unittest.TestCase):
    def test_extract_and_judge(self):
        self.assertEqual(extract_answer('<answer>1</answer> then <answer> 2+3 </answer>'), '2+3')
        self.assertIsNone(extract_answer('<answer>1+2'))
        self.assertEqual(judge(A, NUMS, TARGET)[:2], (1., True))
        self.assertEqual(judge(A, NUMS, TARGET)[2], judge(B_, NUMS, TARGET)[2])
        self.assertNotEqual(judge(A, NUMS, TARGET)[2], judge(C, NUMS, TARGET)[2])
        self.assertEqual(judge(WRONG, NUMS, TARGET)[:2], (1., False))
        self.assertEqual(judge(NOTAG, NUMS, TARGET)[:2], (0., False))
        for bad in ['<answer>(1+2+3)*4 = 24</answer>', '<answer>-1+2+3*4</answer>', '<answer>(1+2+3)*4.0</answer>']:
            self.assertFalse(judge(bad, NUMS, TARGET)[1], bad)

    def test_prompt_is_tinyzero_instruct(self):
        m = build_messages([3, 5, 7, 9], 12)
        self.assertEqual([x['role'] for x in m], ['system', 'user'])
        self.assertIn('Using the numbers [3, 5, 7, 9], create an equation that equals 12.', m[1]['content'])
        self.assertTrue(m[1]['content'].endswith('<answer> (1 + 2) / 3 </answer>.'))


class RewardTests(unittest.TestCase):
    def test_binary_matches_tinyzero_tiers(self):
        scores = [r['score'] for r in call(binary_reward, [A, WRONG, NOTAG], ['p', 'p', 'p'])]
        for actual, expected in zip(scores, [1., .1, 0.]):
            self.assertAlmostEqual(actual, expected)

    def test_coverage_equals_binary_without_collisions(self):
        texts = [A, C, D, WRONG, NOTAG]
        for fn in (coverage_reward, passk2_reward, invfreq_reward):
            if fn is passk2_reward:
                continue  # passk2 merges all correct answers, so three correct ones collide
            self.assertEqual([r['score'] for r in call(fn, texts, ['p'] * 5)],
                             [r['score'] for r in call(binary_reward, texts, ['p'] * 5)])

    def test_collision_values(self):
        # B=5: a, a, b, wrong, no tag. kappa=(B-1)/(B-2)=4/3, l_a=1/4.
        out = call(coverage_reward, [A, B_, C, WRONG, NOTAG], ['p'] * 5)
        self.assertAlmostEqual(out[0]['score'], .1 + .9 * (1 - 4 / 3 * 1 / 4))
        self.assertAlmostEqual(out[2]['score'], 1.)
        self.assertAlmostEqual(out[0]['collision'], .25)
        self.assertEqual(out[0]['group_unique'], 2.)
        half = call(coverage_reward, [A, B_, C, WRONG, NOTAG], ['p'] * 5, alpha=.5)
        self.assertAlmostEqual(half[0]['score'], .1 + .9 * (1 - .5 * 4 / 3 * 1 / 4))
        inv = call(invfreq_reward, [A, B_, C, WRONG, NOTAG], ['p'] * 5)
        self.assertAlmostEqual(inv[0]['score'], .1 + .9 * .5)
        pk = call(passk2_reward, [A, B_, C, WRONG, NOTAG], ['p'] * 5)
        self.assertAlmostEqual(pk[2]['score'], .1 + .9 * (1 - 4 / 3 * 2 / 4))

    def test_groups_recovered_after_reordering(self):
        texts = [A, B_, C, WRONG, NOTAG, D, D, D, WRONG, A]
        ids = ['p'] * 5 + ['q'] * 5
        order = list(range(10))
        random.Random(0).shuffle(order)  # verl's balance_batch reorders responses
        shuffled = call(coverage_reward, [texts[i] for i in order], [ids[i] for i in order])
        direct = call(coverage_reward, texts, ids)
        for k, i in enumerate(order):
            self.assertEqual(shuffled[k], direct[i])

    def test_validation_and_guards(self):
        out = call(coverage_reward, [A, WRONG, NOTAG], ['p', 'q', 'r'])  # val_kwargs.n=1
        self.assertEqual([r['score'] for r in out], [1., .1, 0.])
        with self.assertRaises(ValueError):
            call(coverage_reward, [A, B_], ['p', 'p'])
        with self.assertRaises(ValueError):
            call(coverage_reward, [A, B_, C], ['p', 'p', 'q'])
        with self.assertRaises(ValueError):
            binary_reward(data_sources=['x'], solution_strs=[A], extra_infos=[{}],
                          ground_truths=[{'numbers': NUMS, 'target': TARGET}])
        keys = {frozenset(r) for r in call(coverage_reward, [A, B_, C, WRONG, NOTAG], ['p'] * 5)}
        self.assertEqual(keys, {frozenset({'score', 'acc', 'fmt', 'collision', 'group_unique'})})

    def test_proportional_to_original_coverage_advantage(self):
        for sig in [['a'] * 6 + ['b'] * 2, ['a', 'a', None, 'b', 'c'], ['a'] * 4 + [None] * 3]:
            B = len(sig)
            g = correctness_terms(sig, 'coverage')
            gbar = sum(g) / B
            original, _ = group_statistics(sig, 'coverage')
            for u, v in zip(g, original):
                self.assertAlmostEqual(u - gbar, (B - 1) / B * v)


class UnbiasedUnderDrGRPO(unittest.TestCase):
    """Exhaustive check with a softmax policy over 5 outcomes: correct classes 0,1,2,
    wrong answer with a tag (3), no tag (4). verl Dr. GRPO advantage: A = score - group mean."""
    p = [.31, .17, .08, .26, .18]
    texts = [A, C, D, WRONG, NOTAG]

    def gradient(self, F):
        """grad wrt logits of a function F(p) via chain rule d p_i / d theta_k = p_i (1[i=k] - p_k)."""
        eps, base = 1e-6, list(self.p)
        dF = []
        for i in range(5):
            up = list(base); up[i] += eps
            down = list(base); down[i] -= eps
            dF.append((F(up) - F(down)) / (2 * eps))
        return [sum(dF[i] * base[i] * ((i == k) - base[k]) for i in range(5)) for k in range(5)]

    def estimate(self, fn, B, **kw):
        score = {}
        expected = [0.] * 5
        for ys in itertools.product(range(5), repeat=B):
            prob = math.prod(self.p[y] for y in ys)
            s = [r['score'] for r in call(fn, [self.texts[y] for y in ys], ['p'] * B, **kw)]
            mean = sum(s) / B
            for y, value in zip(ys, s):
                for k in range(5):
                    expected[k] += prob * (value - mean) * ((y == k) - self.p[k]) / B
        return expected

    def check(self, fn, J, B, **kw):
        F = lambda p: .1 * (1 - p[4]) + .9 * J(p)
        target = [(B - 1) / B * x for x in self.gradient(F)]
        actual = self.estimate(fn, B, **kw)
        self.assertLess(max(abs(a - t) for a, t in zip(actual, target)), 1e-8)

    def test_binary(self):
        for B in (3, 5):
            self.check(binary_reward, lambda p: p[0] + p[1] + p[2], B)

    def test_coverage(self):
        for B, alpha in ((3, 1.), (4, 1.), (5, 1.), (6, 1.), (5, .5)):
            self.check(coverage_reward, lambda p, a=alpha: sum(p[:3]) - a / 2 * sum(x * x for x in p[:3]),
                       B, alpha=alpha)

    def test_passk2(self):
        for B in (3, 5):
            self.check(passk2_reward, lambda p: sum(p[:3]) - sum(p[:3]) ** 2 / 2, B)

    def test_invfreq_value_identity(self):
        # E[c_j / n_i] = D_B / B: the heuristic's VALUE targets B-sample coverage...
        B = 4
        value = sum(math.prod(self.p[y] for y in ys) * correctness_terms(
                    [y if y < 3 else None for y in ys], 'invfreq')[0]
                    for ys in itertools.product(range(5), repeat=B))
        D_B = sum(1 - (1 - self.p[i]) ** B for i in range(3))
        self.assertAlmostEqual(value, D_B / B)
        # ...but its score-function gradient is not the gradient of D_B / B.
        F = lambda p: .1 * (1 - p[4]) + .9 * sum(1 - (1 - x) ** B for x in p[:3]) / B
        target = [(B - 1) / B * x for x in self.gradient(F)]
        actual = self.estimate(invfreq_reward, B)
        self.assertGreater(max(abs(a - t) for a, t in zip(actual, target)), 1e-3)


class RolloutStatsTests(unittest.TestCase):
    def test_step_stats(self):
        from verl_ext.rollout_stats import step_stats
        gt = {'numbers': NUMS, 'target': TARGET}
        lines = [{'input': 'p', 'output': t, 'gts': gt} for t in (A, B_, C, WRONG, NOTAG)]
        lines += [{'input': 'q', 'output': t, 'gts': gt} for t in (A, C, D, WRONG, WRONG)]
        s = step_stats(lines)
        self.assertEqual((s['groups'], s['B']), (2, 5))
        self.assertAlmostEqual(s['q'], 6 / 10)
        self.assertAlmostEqual(s['format'], 9 / 10)
        self.assertAlmostEqual(s['collision'], (2 * 1 / 4) / 10)
        self.assertAlmostEqual(s['collision_group_frac'], .5)
        self.assertAlmostEqual(s['unique_per_group'], 2.5)
        d2 = [m for m in (metrics(['a', 'a', 'b', None, None]), metrics(['a', 'b', 'c', None, None]))]
        self.assertAlmostEqual(s['D2'], (d2[0]['D2'] + d2[1]['D2']) / 2)


class AdapterTests(unittest.TestCase):
    def test_prepare_adapter_strips_fsdp_prefix(self):
        import json
        import tempfile
        from pathlib import Path
        try:
            import torch
            from safetensors import safe_open
            from safetensors.torch import save_file
        except ImportError:
            self.skipTest('torch/safetensors not installed')
        from verl_ext.eval_vllm import prepare_adapter
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / 'lora_adapter'
            src.mkdir()
            key = 'base_model.model.model.layers.0._fsdp_wrapped_module.self_attn.q_proj.lora_A.weight'
            save_file({key: torch.zeros(4, 8)}, str(src / 'adapter_model.safetensors'))
            (src / 'adapter_config.json').write_text(json.dumps({'r': 4, 'lora_alpha': 32}))
            path, rank = prepare_adapter(src, tmp)
            self.assertEqual(rank, 4)
            with safe_open(str(Path(path) / 'adapter_model.safetensors'), 'pt') as f:
                self.assertEqual(list(f.keys()), [key.replace('_fsdp_wrapped_module.', '')])
            (src / 'adapter_config.json').write_text(json.dumps({'r': 4, 'lora_alpha': 0}))
            with self.assertRaises(ValueError):
                prepare_adapter(src, tmp)


class AnalyzeHelpers(unittest.TestCase):
    def test_class_normalized(self):
        from analyze import add_class_normalized
        m = metrics(['a', 'a', 'b', None] * 8)
        groups = [{'x': {'metrics': dict(m)}}]
        add_class_normalized(groups, ['x'], {'x': 4})
        out = groups[0]['x']['metrics']
        self.assertAlmostEqual(out['cover16'], m['D16'] / 4)
        self.assertAlmostEqual(out['found_frac'], 2 / 4)


if __name__ == '__main__':
    unittest.main(verbosity=2)
