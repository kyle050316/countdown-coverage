"""Authorized bounded pause for inference calibration, with independent resume guard."""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import time

ROOT = Path('/workspace/countdown-round2-20261108')
OUT = ROOT / 'diagnostics/capability_calibration'
PYTHON = '/workspace/countdown-coverage/.venv/bin/python'
SOFT_SECONDS = 2640  # Stop generation after 44 minutes; leave one minute for cleanup.
HARD_SECONDS = 2700  # Independent watchdog resumes the main process within 45 minutes.
WORK_DEADLINE = 1794177187


def dump(path, obj):
    temp = Path(str(path)+'.tmp'); temp.write_text(json.dumps(obj,indent=2)+'\n'); temp.replace(path)


def identity(pid):
    text = Path(f'/proc/{pid}/stat').read_text()
    return text[text.rfind(')')+2:].split()[19]


def same(pid, start):
    try: return identity(pid)==start
    except (FileNotFoundError, ProcessLookupError): return False


def resume(state, reason):
    if same(state['leader'],state['identity']): os.killpg(state['pgid'],signal.SIGCONT)
    dump(OUT/'resumed.json',dict(time=time.time(),reason=reason,paused_at=state['paused_at'],
         pause_seconds=time.time()-state['paused_at'],main_pgid=state['pgid'],exclude_pause_from_training_speed_analysis=True))


def watch():
    waiting_deadline=time.time()+300
    while not (OUT/'pause.json').exists():
        if time.time()>waiting_deadline: raise RuntimeError('Calibration did not start')
        time.sleep(1)
    state=json.loads((OUT/'pause.json').read_text())
    while not (OUT/'resumed.json').exists():
        if time.time()>=state['hard_resume_at']:
            if (OUT/'probe_pid.json').exists():
                info=json.loads((OUT/'probe_pid.json').read_text())
                if same(info['pid'],info['identity']): os.killpg(info['pid'],signal.SIGKILL)
            resume(state,'independent_watchdog_deadline'); return
        time.sleep(1)


def run():
    if time.time()+HARD_SECONDS > WORK_DEADLINE-7200:
        raise RuntimeError('Need two hours after calibration for original main work and backup')
    assert not (OUT/'pause.json').exists(), 'Never repeat an existing run'
    assert 'RUNNING' in subprocess.check_output(['supervisorctl','status','countdown_calibration_resume'],text=True)
    leader=int(subprocess.check_output(['supervisorctl','pid','countdown_round2'],text=True))
    assert b'continue_1p5.py' in Path(f'/proc/{leader}/cmdline').read_bytes()
    pgid=os.getpgid(leader)
    assert pgid==leader and pgid!=os.getpgrp()
    state=dict(leader=leader,pgid=pgid,identity=identity(leader),paused_at=time.time(),
        hard_resume_at=time.time()+HARD_SECONDS,active=json.loads((ROOT/'active_process.json').read_text()))
    dump(OUT/'pause.json',state)
    child=None
    try:
        os.killpg(pgid,signal.SIGSTOP); time.sleep(2)
        with (OUT/'probe.log').open('x') as log:
            child=subprocess.Popen([PYTHON,'-u',str(ROOT/'code/round2/capability_calibration.py'),
                '--root',str(ROOT),'--out',str(OUT),'--deadline',str(time.time()+SOFT_SECONDS)],
                stdout=log,stderr=subprocess.STDOUT,start_new_session=True,
                env={**os.environ,'HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1',
                     'TOKENIZERS_PARALLELISM':'false','OMP_NUM_THREADS':'4'})
            dump(OUT/'probe_pid.json',dict(pid=child.pid,identity=identity(child.pid)))
            try: code=child.wait(timeout=SOFT_SECONDS+20)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid,signal.SIGKILL);child.wait();code=-9
            dump(OUT/'exit.json',dict(returncode=code,time=time.time()))
    finally:
        if child is not None and child.poll() is None:
            os.killpg(child.pid,signal.SIGKILL);child.wait()
        resume(state,'probe_finished_or_failed')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['run','watch']);a=p.parse_args()
    (run if a.mode=='run' else watch)()
