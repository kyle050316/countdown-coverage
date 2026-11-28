"""Group-aware Countdown rewards for verl v0.6.1 (reward_model.reward_manager=batch).

verl v0.6.1 calls the custom reward function ONCE per training batch, on the driver,
with every response of every group (`BatchRewardManager.verify`). Groups are recovered
from extra_info['id']; each problem occurs at most once per batch, so these groups are
exactly verl's uid groups. Newer verl releases (>=0.7) score responses one at a time
in the streaming reward loop, where a group-dependent reward cannot be computed.

Every method returns score_j = format_score * f_j + (1 - format_score) * g_j, where
f_j = 1 if an <answer> tag is present. The default format_score = 0 gives plain 0/1
correctness for binary; format_score = 0.1 reproduces TinyZero's 0 / 0.1 / 1.0 tiers.

method      poster name                g_j for a correct response (0 if incorrect)
binary      GRPO baseline              1
coverage    Frequency-based reward     1 - alpha*(B-1)/(B-2) * (n_i - 1)/(B - 1)
adaptive    Adaptive balance reward    lambda + 1{n_i = 1}; lambda follows training accuracy
passk2      (optional ablation)        coverage with all correct answers merged into one class
invfreq     (optional ablation)        1 / n_i

n_i: number of responses in the group with the same solution class. The poster writes the
frequency-based reward as 1 - (n_i-1)/(B-1) followed by "corrected group advantages"
B/(B-1)(c - c_bar) - B/(B-2)(l - l_bar). The coverage score above is that correction folded
into the score, so verl's group-mean subtraction yields (B-1)/B times the corrected advantage
(and exactly the same advantage after verl's default std normalization).

With Dr. GRPO (norm_adv_by_std_in_grpo=False), A_j = score_j - group mean and
E[A_j grad log pi(y_j)] = (B-1)/B grad(format_score P(f=1) + (1-format_score) J) with
J = q (binary), q - alpha/2 sum_i p_i^2 (coverage; = D_2/2 at alpha=1), q - q^2/2 (passk2).
adaptive (lambda fixed within a round): the raw update without a baseline (method note,
eq. 3) is unbiased for grad[D_B/B + lambda q]; after group-mean centering it is unbiased for
(B-1)/B grad[D_{B-1}/(B-1) + lambda q], because for k != j only the singleton indicator of
y_k depends on y_j. With verl's default GRPO (advantage / group std) none of these identities
hold and the scores are reward shaping. invfreq is a heuristic in every setting.

adaptive keeps lambda in module state: verl v0.6.1 loads the reward module once and calls it
synchronously on the driver (keep reward_model.launch_reward_fn_async=False). After every
TRAINING batch (groups of size > 1) lambda is updated from the batch accuracy q with the rule
used in round2/rewards.py: ema = decay*ema + (1-decay)*q;
lambda = clip(lambda + rate*(qmin - ema)/max(qmin, 0.05), 0, cap). Validation batches
(val_kwargs.n = 1) return plain accuracy and never update lambda.
"""
import json
import math
import os
import sys
from collections import Counter
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:  # verl imports this file by path, not as part of a package
    sys.path.insert(0, str(_ROOT))

from verl_ext.task import judge  # noqa: E402

FORMAT_SCORE = 0.
METHODS = ('binary', 'coverage', 'adaptive', 'passk2', 'invfreq')
ADAPTIVE_DEFAULTS = {'lambda0': 1., 'lambda_rate': .05, 'lambda_cap': 5., 'ema_decay': .9}
_ADAPTIVE = {'lambda': None, 'ema': None, 'updates': 0}


def reset_adaptive(lambda0=ADAPTIVE_DEFAULTS['lambda0']):
    _ADAPTIVE.update({'lambda': float(lambda0), 'ema': None, 'updates': 0})


def update_lambda(lam, ema, q, qmin, rate=.05, cap=5., decay=.9):
    ema = q if ema is None else decay * ema + (1 - decay) * q
    return min(cap, max(0., lam + rate * (qmin - ema) / max(qmin, .05))), ema


def correctness_terms(signatures, method, alpha=1., lam=1.):
    """g_j for one group. `signatures`: class signature per response, None if incorrect."""
    B = len(signatures)
    c = [float(s is not None) for s in signatures]
    if method == 'binary' or B == 1:  # B == 1: validation (val_kwargs.n=1) -> plain accuracy
        return c
    if B < 3:
        raise ValueError(f'{method} needs at least 3 responses per problem; got rollout.n={B}')
    if method == 'passk2':
        signatures = ['correct' if s is not None else None for s in signatures]
        method = 'coverage'
    counts = Counter(s for s in signatures if s is not None)
    if method == 'coverage':
        kappa = alpha * (B - 1) / (B - 2)
        return [u - kappa * (counts[s] - 1) / (B - 1) if s is not None else 0.
                for u, s in zip(c, signatures)]
    if method == 'adaptive':
        return [lam + float(counts[s] == 1) if s is not None else 0. for s in signatures]
    if method == 'invfreq':
        return [1. / counts[s] if s is not None else 0. for s in signatures]
    raise ValueError(f'unknown method {method!r}; choose from {METHODS}')


def _groups(extra_infos):
    groups = {}
    for i, info in enumerate(extra_infos):
        key = info.get('id') if isinstance(info, dict) else None
        if key is None:
            raise ValueError('extra_info.id is missing; build the parquet files with verl_ext/make_parquet.py')
        groups.setdefault(key, []).append(i)
    sizes = sorted({len(v) for v in groups.values()})
    if len(sizes) != 1:
        raise ValueError(f'unequal group sizes {sizes}: a problem id occurs twice in one batch '
                         'or a group was split; refusing to compute group rewards')
    return list(groups.values()), sizes[0]


def score_batch(method, solution_strs, ground_truths, extra_infos, alpha=1., format_score=FORMAT_SCORE,
                qmin=None, **adaptive):
    settings = {**ADAPTIVE_DEFAULTS, **adaptive}
    judged = [judge(text, gt['numbers'], gt['target']) for text, gt in zip(solution_strs, ground_truths)]
    groups, B = _groups(extra_infos)
    training = B > 1
    lam = None
    if method == 'adaptive':
        if training and qmin is None:
            raise ValueError('adaptive needs custom_reward_function.reward_kwargs.qmin (see verl_ext/calibrate_qmin.py)')
        if _ADAPTIVE['lambda'] is None:
            reset_adaptive(settings['lambda0'])
        lam = _ADAPTIVE['lambda']
    out = [None] * len(judged)
    log = {'q': 0., 'fmt': 0., 'collision': 0., 'collision_groups': 0., 'unique': 0., 'singletons': 0.}
    for members in groups:
        signatures = [judged[i][2] for i in members]
        g = correctness_terms(signatures, method, alpha, lam)
        counts = Counter(s for s in signatures if s is not None)
        for j, i in enumerate(members):
            fmt, ok, sig, _ = judged[i]
            collision = (counts[sig] - 1) / (B - 1) if ok and training else 0.
            out[i] = {'score': format_score * fmt + (1 - format_score) * g[j],
                      'acc': float(ok), 'fmt': fmt, 'collision': collision,
                      'group_unique': float(len(counts))}
            if lam is not None:
                out[i]['lambda'] = lam
            log['q'] += float(ok); log['fmt'] += fmt; log['collision'] += collision
        log['collision_groups'] += float(any(n > 1 for n in counts.values()))
        log['unique'] += len(counts)
        log['singletons'] += sum(n == 1 for n in counts.values())
    responses = len(judged)
    record = {'kind': 'train' if training else 'val', 'method': method, 'B': B, 'groups': len(groups),
              'q': log['q'] / responses, 'format': log['fmt'] / responses,
              'collision': log['collision'] / responses,
              # groups where coverage and binary scores differ (a correct class repeated)
              'collision_group_frac': log['collision_groups'] / len(groups),
              'unique_per_group': log['unique'] / len(groups),
              'singleton_frac': log['singletons'] / responses}
    record['J_hat'] = record['q'] - record['collision'] / 2 if training else None
    if method == 'coverage':
        record['alpha'] = alpha
    if method == 'adaptive':
        record.update(qmin=qmin, **{'lambda': lam})
        if training:
            _ADAPTIVE['lambda'], _ADAPTIVE['ema'] = update_lambda(
                lam, _ADAPTIVE['ema'], record['q'], qmin, settings['lambda_rate'],
                settings['lambda_cap'], settings['ema_decay'])
            _ADAPTIVE['updates'] += 1
            record.update(q_ema=_ADAPTIVE['ema'], lambda_next=_ADAPTIVE['lambda'], updates=_ADAPTIVE['updates'])
    _append_log(record)
    return out


def _append_log(record):
    """Optional per-call diagnostics: set COVERAGE_REWARD_LOG=/path/file.jsonl."""
    path = os.environ.get('COVERAGE_REWARD_LOG')
    if path:
        with open(path, 'a') as f:
            f.write(json.dumps(record) + '\n')


def _entry(method):
    def compute(data_sources, solution_strs, ground_truths, extra_infos, alpha=1.,
                format_score=FORMAT_SCORE, qmin=None, **kwargs):
        adaptive = {k: float(kwargs[k]) for k in ADAPTIVE_DEFAULTS if k in kwargs}
        values = [alpha, format_score, *adaptive.values()] + ([] if qmin is None else [qmin])
        if not all(math.isfinite(float(v)) for v in values):
            raise ValueError('reward kwargs must be finite numbers')
        return score_batch(method, solution_strs, ground_truths, extra_infos, float(alpha), float(format_score),
                           None if qmin is None else float(qmin), **adaptive)
    compute.__name__ = f'{method}_reward'
    return compute


# Names for custom_reward_function.name
binary_reward = _entry('binary')
coverage_reward = _entry('coverage')
adaptive_reward = _entry('adaptive')
passk2_reward = _entry('passk2')
invfreq_reward = _entry('invfreq')
frequency_reward = coverage_reward  # poster name of the coverage method
compute_score = binary_reward
