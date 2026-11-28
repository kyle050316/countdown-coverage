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

Monitoring. A batch is a VALIDATION batch when every extra_info has split == 'val' (the dev
parquet) or groups have size 1. Validation returns plain accuracy for every method, never
updates lambda, and attaches per-problem diversity of its val_kwargs.n samples (div_D2,
div_D4, div_D8, div_D16: unbiased expected distinct correct classes; div_unique). verl
averages these per problem and logs val-aux/<source>/div_*/mean@n, next to
val-core/<source>/acc/mean@n (accuracy) and acc/best@k (pass@k). For TRAINING batches the
same batch statistics (accuracy, collisions, distinct classes, lambda) are added to verl's
W&B row of that step as train_div/* (commit=False, so verl's own log call commits them).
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

from verl_ext.task import core, judge  # noqa: E402

FORMAT_SCORE = 0.
METHODS = ('binary', 'coverage', 'adaptive', 'passk2', 'invfreq')
ADAPTIVE_DEFAULTS = {'lambda0': 1., 'lambda_rate': .05, 'lambda_cap': 5., 'ema_decay': .9}
_ADAPTIVE = {'lambda': None, 'ema': None, 'updates': 0}
_TRAIN_CALLS = {'n': 0}  # training reward calls == verl global step (runs are never resumed)
WANDB_KEYS = ('q', 'format', 'collision', 'collision_group_frac', 'unique_per_group', 'singleton_frac',
              'J_hat', 'lambda', 'lambda_next', 'q_ema')


def reset_adaptive(lambda0=ADAPTIVE_DEFAULTS['lambda0']):
    _ADAPTIVE.update({'lambda': float(lambda0), 'ema': None, 'updates': 0})


def restore_from_log(path, step):
    """Resume support: restore the step counter and lambda state as they were after `step`.

    scripts/train_verl.sh sets COVERAGE_RESUME_STEP when verl resumes from the checkpoint
    of that step; the reward log holds one training record per step.
    """
    records = [json.loads(s) for s in Path(path).read_text().splitlines() if s.strip()]
    train = [r for r in records if r.get('kind') == 'train' and r.get('step') == step]
    if not train:
        raise ValueError(f'no training record for step {step} in {path}; cannot resume exactly')
    last = train[-1]
    _TRAIN_CALLS['n'] = step
    if last.get('method') == 'adaptive':
        _ADAPTIVE.update({'lambda': last['lambda_next'], 'ema': last['q_ema'], 'updates': last['updates']})
    return last


def _maybe_restore():
    step = os.environ.get('COVERAGE_RESUME_STEP')
    if step and not _TRAIN_CALLS.get('restored'):
        restore_from_log(os.environ['COVERAGE_REWARD_LOG'], int(step))
        _TRAIN_CALLS['restored'] = True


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
    _maybe_restore()
    judged = [judge(text, gt['numbers'], gt['target']) for text, gt in zip(solution_strs, ground_truths)]
    groups, B = _groups(extra_infos)
    validation = B == 1 or all(isinstance(e, dict) and e.get('split') == 'val' for e in extra_infos)
    training = not validation
    reward_method = method if training else 'binary'  # validation always reports plain accuracy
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
        g = correctness_terms(signatures, reward_method, alpha, lam)
        counts = Counter(s for s in signatures if s is not None)
        diversity = {}
        if validation:  # same per-problem values on every sample; verl averages them per problem
            m = core.metrics(signatures)
            diversity = {f'div_D{N}': m[f'D{N}'] for N in core.NS[1:] if f'D{N}' in m}
            diversity['div_unique'] = float(m['unique'])
        for j, i in enumerate(members):
            fmt, ok, sig, _ = judged[i]
            collision = (counts[sig] - 1) / (B - 1) if ok and B > 1 else 0.
            out[i] = {'score': format_score * fmt + (1 - format_score) * g[j],
                      'acc': float(ok), 'fmt': fmt, 'collision': collision,
                      'group_unique': float(len(counts)), **diversity}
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
    record['J_hat'] = record['q'] - record['collision'] / 2 if B > 1 else None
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
    if training:
        _TRAIN_CALLS['n'] += 1
        record['step'] = _TRAIN_CALLS['n']
        _wandb_log(record)
    _append_log(record)
    return out


def _append_log(record):
    """Optional per-call diagnostics: set COVERAGE_REWARD_LOG=/path/file.jsonl."""
    path = os.environ.get('COVERAGE_REWARD_LOG')
    if path:
        with open(path, 'a') as f:
            f.write(json.dumps(record) + '\n')


def _wandb_log(record):
    """Attach training-batch statistics to verl's W&B row for this step, if a run is active.

    verl v0.6.1 computes the reward in the driver process that owns the wandb run and then
    calls wandb.log(metrics, step=global_steps); logging here with the same step and
    commit=False merges both into one row. Skips silently when wandb is not installed or no run
    is active (offline runs still record it and sync later).
    """
    try:
        import wandb
    except ImportError:
        return
    run = getattr(wandb, 'run', None)
    if run is None or record['step'] < getattr(run, 'step', 0):
        return
    data = {f'train_div/{k}': record[k] for k in WANDB_KEYS if record.get(k) is not None}
    wandb.log(data, step=record['step'], commit=False)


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
