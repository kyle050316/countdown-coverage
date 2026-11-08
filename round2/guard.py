"""Independent wall-clock guard for this one authorized eight-hour rental window."""
import argparse
import datetime as dt
import json
import os
from pathlib import Path
import subprocess
import time


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--deadline', type=float, required=True)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--instance', required=True)
    a = p.parse_args()
    assert os.environ.get('CONTAINER_ID') == a.instance
    key = os.environ.get('CONTAINER_API_KEY')
    assert key, 'Instance-scoped Stop credential missing'
    print(json.dumps({'event': 'armed', 'deadline_utc': dt.datetime.fromtimestamp(a.deadline, dt.timezone.utc).isoformat(), 'instance': a.instance}), flush=True)
    while time.time() < a.deadline - 120:
        time.sleep(min(10, max(0.1, a.deadline - 120 - time.time())))
    (a.root / 'STOP_REQUESTED').write_text('Budget deadline: finish current update and save.\n')
    print('{"event":"graceful_stop_requested"}', flush=True)
    # Reserve a minute for supervisor cleanup and the network Stop request.
    while time.time() < a.deadline - 60:
        time.sleep(min(5, max(0.1, a.deadline - 60 - time.time())))
    # These names belong only to this experiment. Never stop portal services.
    try:
        subprocess.run(['supervisorctl', 'stop', 'countdown_round2'], capture_output=True, timeout=15)
    except Exception as e:
        # Cleanup failures must never bypass the platform Stop below.
        print(json.dumps({'event':'local_stop_cleanup_error','type':type(e).__name__}),flush=True)
    try:
        (a.root / 'deadline_reached.json').write_text(json.dumps({'time': time.time(), 'reason': 'eight_hour_budget'}))
    except OSError:
        pass
    # No autostart after the user next restarts their instance.
    for name in ['countdown_round2', 'countdown_round2_guard']:
        cfg = Path('/etc/supervisor/conf.d') / (name + '.conf')
        try:
            if cfg.exists():
                cfg.write_text(cfg.read_text().replace('autostart=true', 'autostart=false'))
        except OSError:
            pass
    while True:
        try:
            result = subprocess.run(['vastai', 'stop', 'instance', a.instance, '--api-key', key], capture_output=True, timeout=45)
            print(json.dumps({'event': 'platform_stop_requested', 'exit_code': result.returncode}), flush=True)
        except Exception as e:
            print(json.dumps({'event': 'platform_stop_error', 'type': type(e).__name__}), flush=True)
        time.sleep(15)


if __name__ == '__main__':
    main()
