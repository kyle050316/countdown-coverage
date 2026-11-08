"""Bounded 0.5B/1.5B training feasibility check, queued after the main GPU job."""
import json
import os
from pathlib import Path
import random
import subprocess
import time

from reasoning_probe import worked_example

ROOT = Path('/workspace/countdown-round2-20261108')
CODE = ROOT / 'code/round2'
OUT = ROOT / 'diagnostics/reasoning_training'
PYTHON = '/workspace/countdown-coverage/.venv/bin/python'
WORK_DEADLINE = 1794177187
MAX_SECONDS = 2700  # At most 45 minutes; preserve another 20 minutes for backup.
PER_MODEL_SECONDS = 1200
RL_STEPS = 25
SFT_QUESTIONS = 256


def load(p): return json.loads(p.read_text())


def dump(p, obj):
    t = Path(str(p) + '.tmp'); t.write_text(json.dumps(obj, indent=2) + '\n'); t.replace(p)


def state(stage, **extra):
    dump(OUT / 'status.json', {'stage': stage, 'time': time.time(), **extra})
    print(stage, json.dumps(extra), flush=True)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    if not (ROOT / 'GPU_COMPLETE').exists():
        raise RuntimeError('The main comparison and its final tests must complete first')
    deadline = min(WORK_DEADLINE - 1200, time.time() + MAX_SECONDS)
    if deadline - time.time() < 1200:
        state('skipped_insufficient_budget'); return
    warm = [json.loads(s) for s in (CODE / 'data/warm.jsonl').read_text().splitlines()]
    groups = {}
    for row in warm:
        groups.setdefault((tuple(row['nums']), row['target']), []).append(row)
    selected = random.Random(2026110818).sample(list(groups), SFT_QUESTIONS)
    prepared = []
    for key in selected:
        for row in groups[key]:
            prepared.append({**row, 'answer': worked_example(row) + '<answer>' + row['answer'] + '</answer>'})
    training = OUT / 'verified_reasoning_warm.jsonl'
    training.write_text(''.join(json.dumps(x) + '\n' for x in prepared))
    models = [('0p5', '/workspace/.hf_home/hub/models--Qwen--Qwen2.5-0.5B-Instruct/snapshots/7ae557604adf67be50417f59c2c2f167def9a775'),
              ('1p5', load(ROOT / 'model.json')['path'])]
    dump(OUT / 'protocol.json', {'models': models, 'deadline': deadline, 'max_seconds': MAX_SECONDS,
         'questions': SFT_QUESTIONS, 'sft_examples': len(prepared), 'sft_epochs': 1, 'sft_lr': 5e-5,
         'rl_steps': RL_STEPS, 'rl_method': 'binary', 'rl_lr': 3e-6, 'rl_prompts': 2,
         'responses': 8, 'max_tokens': 512, 'validation_questions': 32, 'validation_samples': 8,
         'purpose': 'Feasibility and speed only: distinguish prompt, SFT, and short RL stages; not a new five-method comparison.'})
    results = {}
    for name, model_path in models:
        if deadline - time.time() < 600: break
        model_deadline = min(deadline, time.time() + PER_MODEL_SECONDS)
        def run(label, arguments):
            if model_deadline - time.time() < 30: raise TimeoutError('Model budget exhausted')
            state(label, deadline=model_deadline)
            command = [PYTHON, '-u', str(CODE / 'reasoning_train_probe.py'), *arguments,
                '--root', str(ROOT), '--model-path', model_path, '--deadline', str(model_deadline),
                '--max-tokens', '512', '--responses', '8', '--micro', '2', '--seed', '5541']
            start = time.time()
            with (OUT / (label + '.log')).open('x') as log:
                process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                    env={**os.environ, 'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1',
                         'TOKENIZERS_PARALLELISM': 'false', 'OMP_NUM_THREADS': '4'})
                dump(OUT / 'active_process.json', {'pid': process.pid, 'command': command, 'started': start})
                try: code = process.wait(timeout=max(1, model_deadline - time.time()) + 30)
                except subprocess.TimeoutExpired:
                    process.kill(); process.wait(); raise TimeoutError('Model budget exhausted')
            if code: raise RuntimeError(label + ' failed: ' + str(code))
            return time.time() - start
        try:
            initial = OUT / (name + '_initial.jsonl')
            initial_seconds = run(name + '_initial', ['eval', '--file', str(CODE / 'data/val.jsonl'),
                '--out', str(initial), '--samples', '8', '--limit', '32'])
            initial_summary = load(Path(str(initial) + '.summary.json'))
            if not initial_summary['complete']: raise TimeoutError('Initial evaluation incomplete')
            warm_out = ROOT / 'runs' / ('reasoning_warm_' + name)
            warm_seconds = run(name + '_warm', ['warm', '--file', str(training), '--out', str(warm_out),
                '--val-file', str(CODE / 'data/val.jsonl'), '--epochs', '1', '--lr', '0.00005',
                '--sft-batch', '16', '--val-limit', '32', '--val-samples', '8'])
            warm_summary = load(warm_out / 'val_epoch_1.jsonl.summary.json')
            if not warm_summary['complete']: raise TimeoutError('Warm evaluation incomplete')
            result = {'initial': initial_summary, 'initial_seconds_including_load': initial_seconds,
                      'warm': warm_summary, 'warm_seconds_including_validation': warm_seconds}
            results[name] = result; dump(OUT / 'results.json', results)
            if warm_summary['q'] < .01:
                result['rl_skipped'] = 'Fewer than 1% correct samples after warmup; insufficient signal for a short RL feasibility run.'
            elif model_deadline - time.time() < 240:
                result['rl_skipped'] = 'Insufficient time reserved for RL and its validation.'
            else:
                run_out = ROOT / 'runs' / ('reasoning_pilot_' + name)
                elapsed = run(name + '_rl', ['train', '--init', str(warm_out / 'epoch_1'),
                    '--file', str(CODE / 'data/train.jsonl'), '--val-file', str(CODE / 'data/val.jsonl'),
                    '--out', str(run_out), '--method', 'binary', '--steps', str(RL_STEPS),
                    '--lr', '0.000003', '--prompts', '2', '--val-every', str(RL_STEPS),
                    '--save-every', str(RL_STEPS), '--val-limit', '32', '--val-samples', '8'])
                result['rl_seconds_including_validation'] = elapsed
                result['rl_completion'] = load(run_out / 'completed.json')
                summary = run_out / 'val_0025.jsonl.summary.json'
                if summary.exists(): result['rl'] = load(summary)
            dump(OUT / 'results.json', results)
        except (TimeoutError, RuntimeError, FileNotFoundError) as error:
            results.setdefault(name, {})['error'] = str(error); dump(OUT / 'results.json', results)
    state('finished', models=list(results))


if __name__ == '__main__':
    try: main()
    except Exception as error:
        OUT.mkdir(parents=True, exist_ok=True); state('error', message=str(error)); raise
    finally:
        OUT.mkdir(parents=True, exist_ok=True)
        dump(OUT / 'GPU_COMPLETE.json', {'time': time.time(), 'status': load(OUT / 'status.json') if (OUT / 'status.json').exists() else None})
