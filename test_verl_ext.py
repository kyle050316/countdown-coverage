"""CPU tests for the verl integration (no verl, GPU or model weights needed).

    python -m unittest -v test_verl_ext
"""
import itertools
import math
import random
import unittest
from collections import Counter

from core import group_statistics, metrics
from verl_ext import countdown_reward as cr
from verl_ext.countdown_reward import (adaptive_reward, binary_reward, correctness_terms, coverage_reward,
                                       frequency_reward, invfreq_reward, passk2_reward, update_lambda)
from verl_ext.task import build_messages, extract_answer, judge

NUMS, TARGET = [1, 2, 3, 4], 24


def call(fn, texts, ids, split='train', **kw):
    """Mimic verl v0.6.1 BatchRewardManager.verify: interleaved groups, shared extra_info dicts."""
    infos = {i: {'id': i, 'split': split, 'index': 0} for i in ids}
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
    def test_binary_is_zero_one_and_optional_tinyzero_tiers(self):
        scores = [r['score'] for r in call(binary_reward, [A, WRONG, NOTAG], ['p', 'p', 'p'])]
        self.assertEqual(scores, [1., 0., 0.])
        scores = [r['score'] for r in call(binary_reward, [A, WRONG, NOTAG], ['p', 'p', 'p'], format_score=.1)]
        for actual, expected in zip(scores, [1., .1, 0.]):
            self.assertAlmostEqual(actual, expected)

    def test_coverage_equals_binary_without_collisions(self):
        texts = [A, C, D, WRONG, NOTAG]
        self.assertIs(frequency_reward, coverage_reward)
        for fn in (coverage_reward, invfreq_reward):  # passk2 merges all correct answers
            self.assertEqual([r['score'] for r in call(fn, texts, ['p'] * 5)],
                             [r['score'] for r in call(binary_reward, texts, ['p'] * 5)])

    def test_collision_values(self):
        # B=5: a, a, b, wrong, no tag. kappa=(B-1)/(B-2)=4/3, l_a=1/4.
        out = call(coverage_reward, [A, B_, C, WRONG, NOTAG], ['p'] * 5)
        self.assertEqual([round(r['score'], 12) for r in out], [round(2 / 3, 12)] * 2 + [1., 0., 0.])
        self.assertAlmostEqual(out[0]['collision'], .25)
        self.assertEqual(out[0]['group_unique'], 2.)
        half = call(coverage_reward, [A, B_, C, WRONG, NOTAG], ['p'] * 5, alpha=.5)
        self.assertAlmostEqual(half[0]['score'], 1 - .5 * 4 / 3 * 1 / 4)
        tiers = call(coverage_reward, [A, B_, C, WRONG, NOTAG], ['p'] * 5, format_score=.1)
        self.assertAlmostEqual(tiers[0]['score'], .1 + .9 * 2 / 3)
        inv = call(invfreq_reward, [A, B_, C, WRONG, NOTAG], ['p'] * 5)
        self.assertAlmostEqual(inv[0]['score'], .5)
        pk = call(passk2_reward, [A, B_, C, WRONG, NOTAG], ['p'] * 5)
        self.assertAlmostEqual(pk[2]['score'], 1 - 4 / 3 * 2 / 4)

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
        self.assertEqual([r['score'] for r in out], [1., 0., 0.])
        with self.assertRaises(ValueError):
            call(coverage_reward, [A, B_], ['p', 'p'])
        with self.assertRaises(ValueError):
            call(coverage_reward, [A, B_, C], ['p', 'p', 'q'])
        with self.assertRaises(ValueError):
            binary_reward(data_sources=['x'], solution_strs=[A], extra_infos=[{}],
                          ground_truths=[{'numbers': NUMS, 'target': TARGET}])
        keys = {frozenset(r) for r in call(coverage_reward, [A, B_, C, WRONG, NOTAG], ['p'] * 5)}
        self.assertEqual(keys, {frozenset({'score', 'acc', 'fmt', 'collision', 'group_unique'})})

    def test_adaptive_balance_scores_and_lambda_feedback(self):
        cr.reset_adaptive()
        out = call(adaptive_reward, [A, B_, C, WRONG, NOTAG], ['p'] * 5, qmin=.5)
        self.assertEqual([r['score'] for r in out], [1., 1., 2., 0., 0.])  # repeated lambda, unique lambda+1
        self.assertEqual({r['lambda'] for r in out}, {1.})
        # q = 3/5 above qmin=0.5: lambda = 1 + 0.05 * (0.5 - 0.6) / 0.5
        self.assertAlmostEqual(cr._ADAPTIVE['lambda'], .99)
        self.assertAlmostEqual(cr._ADAPTIVE['ema'], .6)
        out = call(adaptive_reward, [A, B_, C, WRONG, NOTAG], ['p'] * 5, qmin=.5)
        self.assertAlmostEqual(out[2]['score'], 1.99)
        val = call(adaptive_reward, [A, WRONG, NOTAG], ['p', 'q', 'r'], qmin=.5)  # validation: accuracy only
        self.assertEqual([r['score'] for r in val], [1., 0., 0.])
        self.assertEqual(cr._ADAPTIVE['updates'], 2)
        cr.reset_adaptive()
        call(adaptive_reward, [WRONG] * 5, ['p'] * 5, qmin=.5)  # q = 0 below target -> lambda up
        self.assertAlmostEqual(cr._ADAPTIVE['lambda'], 1.05)
        lam, ema = 4.99, 0.
        for _ in range(20):
            lam, ema = update_lambda(lam, ema, 0., .5)
        self.assertEqual(lam, 5.)
        with self.assertRaises(ValueError):
            call(adaptive_reward, [A] * 5, ['p'] * 5)  # training batch without qmin
        cr.reset_adaptive()

    def test_adaptive_matches_round2_singleton_when_target_n_equals_B(self):
        # round2/rewards.py: lambda*c + C(n - count, t-1) / C(n-1, t-1); with t = n this is 1{count = 1}.
        sig = ['a', 'a', 'b', None, 'c']
        B, lam = len(sig), 1.7
        counts = Counter(s for s in sig if s)
        round2 = [lam * float(s is not None) + (math.comb(B - counts[s], B - 1) / math.comb(B - 1, B - 1)
                  if s is not None and B - counts[s] >= B - 1 else 0.) for s in sig]
        self.assertEqual(correctness_terms(sig, 'adaptive', lam=lam), round2)

    def test_calibrate_qmin(self):
        from verl_ext.calibrate_qmin import calibrate
        records = [{'kind': 'train', 'q': .2}] * 5 + [{'kind': 'val', 'q': .9}] + [{'kind': 'train', 'q': .6}] * 50
        out = calibrate(records)
        self.assertAlmostEqual(out['q_ref'], .6)
        self.assertAlmostEqual(out['q_min'], .58)
        with self.assertRaises(ValueError):
            calibrate(records[:10])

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

    def check(self, fn, J, B, format_score=.1, **kw):
        F = lambda p: format_score * (1 - p[4]) + (1 - format_score) * J(p)
        target = [(B - 1) / B * x for x in self.gradient(F)]
        actual = self.estimate(fn, B, format_score=format_score, **kw)
        self.assertLess(max(abs(a - t) for a, t in zip(actual, target)), 1e-8)

    def test_binary(self):
        for B in (3, 5):
            self.check(binary_reward, lambda p: p[0] + p[1] + p[2], B)

    def test_default_zero_one_reward(self):
        self.check(binary_reward, lambda p: p[0] + p[1] + p[2], 5, format_score=0.)
        self.check(coverage_reward, lambda p: sum(p[:3]) - sum(x * x for x in p[:3]) / 2, 5, format_score=0.)

    def test_coverage(self):
        for B, alpha in ((3, 1.), (4, 1.), (5, 1.), (6, 1.), (5, .5)):
            self.check(coverage_reward, lambda p, a=alpha: sum(p[:3]) - a / 2 * sum(x * x for x in p[:3]),
                       B, alpha=alpha)

    def test_passk2(self):
        for B in (3, 5):
            self.check(passk2_reward, lambda p: sum(p[:3]) - sum(p[:3]) ** 2 / 2, B)

    def test_adaptive_singleton_raw_and_centered(self):
        # Method note eq. (5): raw weights are unbiased for grad[D_B/B + lam q]; group-mean
        # centering keeps unbiasedness but for (B-1)/B grad[D_{B-1}/(B-1) + lam q].
        lam = .7
        lagrangian = lambda N: (lambda p: sum(1 - (1 - x) ** N for x in p[:3]) / N + lam * sum(p[:3]))
        for B in (3, 4, 5):
            raw, centered = [0.] * 5, [0.] * 5
            for ys in itertools.product(range(5), repeat=B):
                prob = math.prod(self.p[y] for y in ys)
                r = correctness_terms([y if y < 3 else None for y in ys], 'adaptive', lam=lam)
                mean = sum(r) / B
                for y, value in zip(ys, r):
                    for k in range(5):
                        score = (y == k) - self.p[k]
                        raw[k] += prob * value * score / B
                        centered[k] += prob * (value - mean) * score / B
            target_raw = self.gradient(lagrangian(B))
            target_centered = [(B - 1) / B * x for x in self.gradient(lagrangian(B - 1))]
            self.assertLess(max(abs(a - t) for a, t in zip(raw, target_raw)), 1e-8)
            self.assertLess(max(abs(a - t) for a, t in zip(centered, target_centered)), 1e-8)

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
        actual = self.estimate(invfreq_reward, B, format_score=.1)
        self.assertGreater(max(abs(a - t) for a, t in zip(actual, target)), 1e-3)


class MonitoringTests(unittest.TestCase):
    def setUp(self):
        cr.reset_adaptive()
        cr._TRAIN_CALLS.clear(); cr._TRAIN_CALLS['n'] = 0

    def test_dev_validation_reports_accuracy_and_diversity(self):
        texts = [A, B_, C, WRONG] * 4  # 16 samples of one dev problem: classes a (8), b (4)
        for fn in (coverage_reward, adaptive_reward):
            out = call(fn, texts, ['dev'] * 16, split='val', qmin=.5)
            self.assertEqual([r['score'] for r in out], [1., 1., 1., 0.] * 4)  # plain accuracy
            m = metrics([judge(t, NUMS, TARGET)[2] for t in texts])
            for key in ('D2', 'D4', 'D8', 'D16'):
                self.assertAlmostEqual(out[0][f'div_{key}'], m[key])
            self.assertEqual(out[5]['div_unique'], 2.)
        self.assertEqual(cr._ADAPTIVE['updates'], 0)  # validation never moves lambda
        self.assertEqual(cr._TRAIN_CALLS['n'], 0)

    def test_training_stats_join_verls_wandb_row(self):
        import sys
        import types
        calls = []
        fake = types.SimpleNamespace(run=types.SimpleNamespace(step=0),
                                     log=lambda data, step, commit: calls.append((data, step, commit)))
        sys.modules['wandb'] = fake
        try:
            call(adaptive_reward, [A, B_, C, WRONG, NOTAG], ['p'] * 5, qmin=.5)
            call(adaptive_reward, [A, B_, C, WRONG, NOTAG], ['p'] * 5, qmin=.5)
            call(adaptive_reward, [A, WRONG, NOTAG] * 16, ['d'] * 48, split='val', qmin=.5)
            fake.run.step = 10  # W&B already past our step (e.g. a resumed attempt): do not log
            call(adaptive_reward, [A, B_, C, WRONG, NOTAG], ['p'] * 5, qmin=.5)
        finally:
            del sys.modules['wandb']
        self.assertEqual([(s, c) for _, s, c in calls], [(1, False), (2, False)])
        self.assertAlmostEqual(calls[0][0]['train_div/q'], .6)
        self.assertAlmostEqual(calls[0][0]['train_div/lambda'], 1.)
        self.assertAlmostEqual(calls[1][0]['train_div/lambda'], .99)

    def test_resume_restores_step_and_lambda(self):
        import os
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            log = os.path.join(tmp, 'reward_log.jsonl')
            os.environ['COVERAGE_REWARD_LOG'] = log
            try:
                for _ in range(3):
                    call(adaptive_reward, [WRONG] * 5, ['p'] * 5, qmin=.5)  # lambda rises each step
                lam3 = cr._ADAPTIVE['lambda']
                call(adaptive_reward, [WRONG] * 5, ['p'] * 5, qmin=.5)
                cr.reset_adaptive(); cr._TRAIN_CALLS.clear(); cr._TRAIN_CALLS['n'] = 0
                os.environ['COVERAGE_RESUME_STEP'] = '3'
                out = call(adaptive_reward, [A] * 5, ['p'] * 5, qmin=.5)
                self.assertEqual(out[0]['lambda'], lam3)  # step 4 uses lambda as after step 3
                self.assertEqual(cr._TRAIN_CALLS['n'], 4)
            finally:
                os.environ.pop('COVERAGE_REWARD_LOG', None)
                os.environ.pop('COVERAGE_RESUME_STEP', None)
                cr._TRAIN_CALLS.clear(); cr._TRAIN_CALLS['n'] = 0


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
