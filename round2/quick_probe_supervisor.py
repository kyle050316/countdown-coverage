"""Temporarily freeze the main process group; always resume, with independent watchdog."""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import time

ROOT = Path('/workspace/countdown-round2-20261108')
OUT = ROOT / 'diagnostics/reasoning_quick'
STATE = OUT / 'pause.json'
PYTHON = '/workspace/countdown-coverage/.venv/bin/python'
SOFT_SECONDS = 600
HARD_SECONDS = 720
WORK_DEADLINE = 1794177187
MODEL_HALF = '/workspace/.hf_home/hub/models--Qwen--Qwen2.5-0.5B-Instruct/snapshots/7ae557604adf67be50417f59c2c2f167def9a775'
WATCH_SERVICE = 'countdown_quick_resume'
FEWSHOT = False


def write(path, obj):
    tmp = Path(str(path) + '.tmp'); tmp.write_text(json.dumps(obj, indent=2) + '\n'); tmp.replace(path)


def identity(pid):
    # /proc start-time prevents a watchdog from signaling a reused PID.
    s = Path(f'/proc/{pid}/stat').read_text()
    return s[s.rfind(')') + 2:].split()[19]


def resume(state, reason):
    try:
        if identity(state['leader']) == state['identity']:
            os.killpg(state['pgid'], signal.SIGCONT)
    except ProcessLookupError:
        pass
    except FileNotFoundError:
        pass
    write(OUT / 'resumed.json', {'time': time.time(), 'reason': reason,
          'paused_at': state['paused_at'], 'pause_seconds': time.time() - state['paused_at'],
          'main_pgid': state['pgid'], 'exclude_pause_from_training_speed_analysis': True})


def watch():
    wait_until = time.time() + 1200
    while time.time() < wait_until:
        if (OUT / 'resumed.json').exists():
            return
        if STATE.exists():
            state = json.loads(STATE.read_text())
            if time.time() >= state['hard_resume_at']:
                child = OUT / 'probe_pid.json'
                if child.exists():
                    info = json.loads(child.read_text())
                    try:
                        if identity(info['pid']) == info['identity']:
                            os.killpg(info['pid'], signal.SIGKILL)
                    except (FileNotFoundError, ProcessLookupError):
                        pass
                resume(state, 'independent_watchdog_deadline')
                return
        time.sleep(2)


def run():
    if time.time() > WORK_DEADLINE - 7200:
        raise RuntimeError('Insufficient reserve for main experiment and backups')
    if STATE.exists():
        raise RuntimeError('Do not repeat a completed or active diagnostic')
    watch_status = subprocess.check_output(['supervisorctl', 'status', WATCH_SERVICE], text=True)
    if 'RUNNING' not in watch_status:
        raise RuntimeError('Independent resume watchdog must already be running')
    leader = int(subprocess.check_output(['supervisorctl', 'pid', 'countdown_round2'], text=True).strip())
    command = Path(f'/proc/{leader}/cmdline').read_bytes()
    if b'continue_1p5.py' not in command:
        raise RuntimeError('Unexpected main process identity')
    pgid = os.getpgid(leader)
    if pgid != leader or pgid == os.getpgrp():
        raise RuntimeError('Main process group is not isolated')
    OUT.mkdir(parents=True, exist_ok=True)
    active = json.loads((ROOT / 'active_process.json').read_text())
    state = {'leader': leader, 'pgid': pgid, 'identity': identity(leader), 'active': active,
             'paused_at': time.time(), 'hard_resume_at': time.time() + HARD_SECONDS}
    write(STATE, state)
    child = None
    try:
        os.killpg(pgid, signal.SIGSTOP)
        # Let already submitted kernels drain. The frozen job keeps its GPU memory.
        time.sleep(2)
        soft_deadline = time.time() + SOFT_SECONDS
        with (OUT / 'probe.log').open('x') as log:
            child = subprocess.Popen([PYTHON, '-u', str(ROOT / 'code/round2/reasoning_probe.py'),
                 '--root', str(ROOT), '--out', str(OUT), '--deadline', str(soft_deadline),
                 '--model-half', MODEL_HALF] + (['--fewshot', '--questions', '8'] if FEWSHOT else []), stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
                 env={**os.environ, 'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1',
                      'TOKENIZERS_PARALLELISM': 'false', 'OMP_NUM_THREADS': '4'})
            write(OUT / 'probe_pid.json', {'pid': child.pid, 'identity': identity(child.pid)})
            try:
                code = child.wait(timeout=SOFT_SECONDS + 40)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL); child.wait(); code = -9
            write(OUT / 'exit.json', {'returncode': code, 'time': time.time()})
    finally:
        if child is not None and child.poll() is None:
            os.killpg(child.pid, signal.SIGKILL); child.wait()
        resume(state, 'probe_finished_or_failed')


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('mode', choices=['run', 'watch']); p.add_argument('--fewshot', action='store_true'); a = p.parse_args()
    if a.fewshot:
        FEWSHOT = True
        OUT = ROOT / 'diagnostics/reasoning_fewshot'
        STATE = OUT / 'pause.json'
        WATCH_SERVICE = 'countdown_fewshot_resume'
    (run if a.mode == 'run' else watch)()
