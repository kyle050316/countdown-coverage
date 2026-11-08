"""Inference-only continuation, run under the GPU lock after the original main job."""
import json
import os
from pathlib import Path
import signal
import subprocess
import time

ROOT = Path('/workspace/countdown-round2-20261108')
OUT = ROOT/'diagnostics/capability_calibration'
PYTHON = '/workspace/countdown-coverage/.venv/bin/python'
DEADLINE = 1794175987  # 22:13:07 UTC: leave at least 20 minutes before GPU work cutoff.
MAX_SECONDS = 1800


def dump(path, value):
    temporary = Path(str(path)+'.tmp')
    temporary.write_text(json.dumps(value, indent=2)+'\n')
    temporary.replace(path)


def finish(status, **extra):
    dump(OUT/'confirmation_queue_status.json', dict(status=status, time=time.time(), **extra))
    pending = json.loads((ROOT/'EXTRA_GPU_PENDING.json').read_text())
    pending.update(gpu_work_pending=False, status=status, finished=time.time())
    dump(ROOT/'EXTRA_GPU_PENDING.json', pending)


def main():
    assert (ROOT/'GPU_COMPLETE').exists(), 'Original main matrix and evaluation must finish first'
    assert (OUT/'resumed.json').exists(), 'Original diagnostic must have released its pause'
    completed = json.loads((OUT/'completed.json').read_text())
    if completed['complete']:
        finish('already_complete'); return
    if (ROOT/'STOP_REQUESTED').exists() or DEADLINE-time.time() < 300:
        finish('skipped_insufficient_remaining_budget'); return
    end = min(DEADLINE, time.time()+MAX_SECONDS)
    dump(OUT/'confirmation_queue_status.json', dict(status='running', time=time.time(), deadline=end,
         inference_only=True, training=False, main_process_paused=False))
    with (OUT/'confirmation_finish.log').open('x') as log:
        child = subprocess.Popen([PYTHON, '-u', str(ROOT/'code/round2/capability_calibration.py'),
            '--root', str(ROOT), '--out', str(OUT), '--deadline', str(end), '--resume-confirmation'],
            start_new_session=True, stdout=log, stderr=subprocess.STDOUT,
            env={**os.environ, 'HF_HUB_OFFLINE':'1', 'TRANSFORMERS_OFFLINE':'1',
                 'TOKENIZERS_PARALLELISM':'false', 'OMP_NUM_THREADS':'4'})
        try:
            code = child.wait(timeout=max(1, end-time.time())+20)
        except subprocess.TimeoutExpired:
            os.killpg(child.pid, signal.SIGKILL)
            child.wait(); code = -9
        finally:
            if child.poll() is None:
                os.killpg(child.pid, signal.SIGKILL); child.wait()
    completed = json.loads((OUT/'completed.json').read_text())
    finish('complete' if code == 0 and completed['complete'] else 'incomplete', returncode=code)


if __name__ == '__main__':
    main()
