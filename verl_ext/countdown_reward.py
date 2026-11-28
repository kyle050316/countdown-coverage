"""Group-aware Countdown rewards for verl v0.6.1 (reward_model.reward_manager=batch).

verl v0.6.1 calls the custom reward function ONCE per training batch, on the driver,
with every response of every group (`BatchRewardManager.verify`). Groups are recovered
from extra_info['id']; each problem occurs at most once per batch, so these groups are
exactly verl's uid groups. Newer verl releases (>=0.7) score responses one at a time
in the streaming reward loop, where a group-dependent reward cannot be computed.

Every method returns

    score_j = FORMAT_SCORE * f_j + (1 - FORMAT_SCORE) * g_j,

where f_j = 1 if an <answer> tag is present (TinyZero's 0 / 0.1 / 1.0 tiers when g = c)
and g_j depends on the method. With Dr. GRPO (algorithm.norm_adv_by_std_in_grpo=False)
verl's advantage is A_j = score_j - mean(score in group), so for a group of B responses

    E[A_j * grad log pi(y_j)] = (B-1)/B * grad( FORMAT_SCORE * P(f=1) + (1-FORMAT_SCORE) * J ).

With verl's default GRPO (advantage divided by the group std) this identity no longer holds:
the scores below are then reward shaping. Std normalization makes the advantage invariant to
affine changes of a group's scores, so two methods coincide in every group whose scores take
only two distinct values with the same split (e.g. coverage and invfreq on an all-correct group).

method    g_j                                   J (the objective g is unbiased for)
binary    c_j                                   q                    (Dr. GRPO / RLOO)
coverage  c_j - alpha*(B-1)/(B-2) * l_j         q - alpha/2 * sum_i p_i^2   (= D_2/2 at alpha=1)
passk2    coverage with all correct answers     q - q^2/2            (= pass@2/2)
          merged into one class
invfreq   c_j / n_i                             heuristic; E[g_j] = D_B/B, but the
                                                gradient is NOT that of D_B/B

c_j: correct; n_i: number of responses in the group with the same solution class as y_j;
l_j = (n_i - 1)/(B - 1) for correct responses, 0 otherwise. With no repeated class in a
group, coverage and binary give identical scores, so they differ only through collisions.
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

FORMAT_SCORE = 0.1
METHODS = ('binary', 'coverage', 'passk2', 'invfreq')


def correctness_terms(signatures, method, alpha=1.):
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


def score_batch(method, solution_strs, ground_truths, extra_infos, alpha=1., format_score=FORMAT_SCORE):
    judged = [judge(text, gt['numbers'], gt['target']) for text, gt in zip(solution_strs, ground_truths)]
    groups, B = _groups(extra_infos)
    out = [None] * len(judged)
    log = {'q': 0., 'fmt': 0., 'collision': 0., 'collision_groups': 0., 'unique': 0.}
    for members in groups:
        signatures = [judged[i][2] for i in members]
        g = correctness_terms(signatures, method, alpha)
        counts = Counter(s for s in signatures if s is not None)
        for j, i in enumerate(members):
            fmt, ok, sig, _ = judged[i]
            collision = (counts[sig] - 1) / (B - 1) if ok and B > 1 else 0.
            out[i] = {'score': format_score * fmt + (1 - format_score) * g[j],
                      'acc': float(ok), 'fmt': fmt, 'collision': collision,
                      'group_unique': float(len(counts))}
            log['q'] += float(ok); log['fmt'] += fmt; log['collision'] += collision
        log['collision_groups'] += float(any(n > 1 for n in counts.values()))
        log['unique'] += len(counts)
    _append_log(method, alpha, B, len(groups), len(judged), log)
    return out


def _append_log(method, alpha, B, groups, responses, log):
    """Optional per-call diagnostics: set COVERAGE_REWARD_LOG=/path/file.jsonl."""
    path = os.environ.get('COVERAGE_REWARD_LOG')
    if not path:
        return
    q, l = log['q'] / responses, log['collision'] / responses
    record = {'kind': 'train' if B > 1 else 'val', 'method': method, 'alpha': alpha, 'B': B,
              'groups': groups, 'q': q, 'format': log['fmt'] / responses, 'collision': l,
              'J_hat': q - l / 2 if B > 1 else None,
              # groups where coverage and binary scores differ (a correct class repeated)
              'collision_group_frac': log['collision_groups'] / groups,
              'unique_per_group': log['unique'] / groups}
    with open(path, 'a') as f:
        f.write(json.dumps(record) + '\n')


def _entry(method):
    def compute(data_sources, solution_strs, ground_truths, extra_infos, alpha=1.,
                format_score=FORMAT_SCORE, **unused):
        if not math.isfinite(float(alpha)):
            raise ValueError('alpha must be finite')
        return score_batch(method, solution_strs, ground_truths, extra_infos, float(alpha), float(format_score))
    compute.__name__ = f'{method}_reward'
    return compute


# Names for custom_reward_function.name
binary_reward = _entry('binary')
coverage_reward = _entry('coverage')
passk2_reward = _entry('passk2')
invfreq_reward = _entry('invfreq')
compute_score = binary_reward
