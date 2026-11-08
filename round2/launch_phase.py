"""Launch a reviewed next phase only after the previous controller has exited."""
import argparse
import json
from pathlib import Path
import subprocess

ROOT=Path('/workspace/countdown-round2-20261108')
p=argparse.ArgumentParser();p.add_argument('phase',choices=['pilot','compare']);a=p.parse_args()
status=json.loads((ROOT/'status.json').read_text())
expected={'pilot':'preparation_complete_needs_review','compare':'pilots_complete_needs_review'}[a.phase]
if status['stage']!=expected:raise RuntimeError('Previous phase needs review: '+status['stage'])
if a.phase=='compare' and not (ROOT/'protocol_locked.json').exists():raise RuntimeError('Protocol not locked')
def pid(name):
    result=subprocess.run(['supervisorctl','pid',name],capture_output=True,text=True)
    output=result.stdout.strip()
    # supervisorctl returns status 7 with PID 0 for an exited one-off process.
    if output.isdigit():return int(output)
    raise RuntimeError('Cannot establish supervisor process state: '+name)
if pid('countdown_round2')>0:raise RuntimeError('Previous phase still running')
if pid('countdown_round2_guard')<=0:raise RuntimeError('Budget guard is not running')
config=Path('/etc/supervisor/conf.d/countdown_round2.conf')
text=config.read_text()
lines=text.splitlines()
for i,line in enumerate(lines):
    if line.startswith('command='):lines[i]=f'command=/usr/bin/flock -n /workspace/countdown-gpu.lock /workspace/countdown-coverage/.venv/bin/python -u {ROOT}/code/run_experiment.py {a.phase}'
    if line.startswith('stdout_logfile='):lines[i]=f'stdout_logfile={ROOT}/logs/controller_{a.phase}.log'
config.write_text('\n'.join(lines)+'\n')
for command in [['supervisorctl','reread'],['supervisorctl','update'],['supervisorctl','start','countdown_round2']]:
    subprocess.run(command,check=True)
