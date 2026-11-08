"""Continue the user's selected 1.5B initialization within the original budget."""
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from run_experiment import ROOT, DATA, WORK_DEADLINE, load, dump, state, run, evaluation, compare

# Shared settings are fixed before any main-run or final-test result is observed.
METHODS = ['binary', 'coverage', 'correctness', 'fixed', 'adaptive']
SEEDS = [41, 42]
STEP_OPTIONS = [200, 150, 100, 50]
LR = 3e-6
BACKUP_BUFFER_SECONDS = 900


def main():
    preparation = load(ROOT/'preparation.json')
    adapter = str(ROOT/'runs/shared_warm/epoch_2')
    assert preparation['adapter'] == adapter
    assert load(ROOT/'model.json')['repo'] == 'Qwen/Qwen2.5-1.5B-Instruct'
    assert not (ROOT/'protocol_locked.json').exists()
    assert not list((ROOT/'eval').glob('*_test.jsonl'))
    preparation['startup_decision'] = {
        'user_instruction': '先按照1.5B试一试',
        'decision': 'Proceed with 1.5B epoch 2 despite q=.04639 being below the provisional .05 gate.',
        'interpretation': 'Exploratory reward comparison; low-signal limitation must remain visible.',
        'time': time.time(),
    }
    dump(ROOT/'preparation.json', preparation)
    preparation['train_probe'] = evaluation('selected_train_probe', adapter, 'train_probe', 128, 32)
    preparation['train_calibration'] = evaluation('selected_train_calibration', adapter, 'train_calibration', 128, 16)
    dump(ROOT/'preparation.json', preparation)
    pilot_steps = []
    for method in ['binary', 'adaptive']:
        label = 'pilot_selected_'+method
        out = ROOT/'runs'/label
        run(label, ['train', '--init', adapter, '--file', str(DATA/'train.jsonl'),
            '--val-file', str(DATA/'val.jsonl'), '--out', str(out), '--method', method,
            '--steps', '25', '--val-every', '25', '--val-limit', '32', '--val-samples', '16',
            '--save-every', '25', '--lr', str(LR), '--seed', '30',
            '--qmin', str(.9*preparation['train_calibration']['q'])])
        assert load(out/'completed.json')['complete']
        records = [json.loads(s) for s in (out/'train.jsonl').read_text().splitlines()]
        assert records[-1]['optimizer_steps'] > 0
        for record in records:
            assert all(math.isfinite(record[key]) for key in ['grad_norm', 'loss', 'parameter_update_norm', 'seconds'])
        pilot_steps.extend(record['seconds'] for record in records[5:])

    # Allow more backward passes as correctness improves, and reserve all tests.
    p90 = sorted(pilot_steps)[math.ceil(.9*len(pilot_steps))-1]
    seconds_per_step = max(8., 1.6*p90)
    matrix = [[method, seed] for method in METHODS for seed in SEEDS]
    validation_seconds = preparation['validation']['seconds']
    final_eval_seconds = (len(matrix)+1)*validation_seconds*2*1.35
    calibration_seconds = 2*preparation['train_calibration']['seconds']*1.35
    remaining = WORK_DEADLINE-time.time()
    estimates = {}
    for steps in STEP_OPTIONS:
        # 32-question x 16-sample validation every 50 steps, plus model/save overhead.
        validation_overhead = len(matrix)*(steps//50)*validation_seconds/8*1.35
        estimates[steps] = (len(matrix)*steps*seconds_per_step + final_eval_seconds
                           + calibration_seconds + validation_overhead + 600 + BACKUP_BUFFER_SECONDS)
    feasible = [steps for steps in STEP_OPTIONS if estimates[steps] < remaining]
    review = {'pilot_median_seconds': statistics.median(pilot_steps), 'pilot_p90_seconds': p90,
              'forecast_seconds_per_step': seconds_per_step, 'remaining_seconds': remaining,
              'estimated_total_seconds_by_steps': estimates, 'final_test_accessed': False,
              'engineering_checks_passed': True}
    dump(ROOT/'selected_pilot_review.json', review)
    if not feasible:
        state('insufficient_budget_for_balanced_matrix', **review)
        return
    protocol = {'work_deadline': WORK_DEADLINE, 'adapter': adapter,
                'model': load(ROOT/'model.json'), 'matrix': matrix, 'steps': feasible[0],
                'lr': LR, 'responses': 16, 'prompts': 4, 'val_every': 50,
                'test_questions': 256, 'test_samples': 32, 'target_n': 8,
                'training_file': str(DATA/'train.jsonl'), 'locked_at': time.time(),
                'selection': 'Largest predeclared step option fitting conservative pilot-based forecast; no final-test access.',
                'startup_decision': preparation['startup_decision'], 'runtime_review': review}
    dump(ROOT/'code_hashes_main.json', {str(p.relative_to(ROOT/'code')): hashlib.sha256(p.read_bytes()).hexdigest()
                                      for p in sorted((ROOT/'code').rglob('*.py'))})
    dump(ROOT/'protocol_locked.json', protocol)
    state('main_protocol_locked', steps=protocol['steps'], matrix=matrix, **review)
    compare()


if __name__ == '__main__':
    try:
        main()
    except Exception as e:
        state('error', phase='user_selected_1p5', error_type=type(e).__name__, message=str(e))
        raise
