"""One-instance deadline guard; credentials come only from the Vast environment."""
import argparse
import datetime
import json
import os
from pathlib import Path
import subprocess
import time


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--deadline', required=True, type=float)
    ap.add_argument('--instance', required=True)
    args = ap.parse_args()
    if os.environ.get('CONTAINER_ID') != args.instance:
        raise RuntimeError('Refusing to stop an instance other than this container')
    key = os.environ.get('CONTAINER_API_KEY')
    if not key:
        raise RuntimeError('Missing instance-scoped credential')
    print(json.dumps({'event': 'armed', 'instance': args.instance,
                      'deadline_utc': datetime.datetime.fromtimestamp(
                          args.deadline, datetime.timezone.utc).isoformat()}), flush=True)
    while time.time() < args.deadline:
        time.sleep(min(30, max(0, args.deadline - time.time())))
    # Keep retrying now, but do not shut down a future user-requested restart.
    config = Path('/etc/supervisor/conf.d/countdown_budget_guard.conf')
    if config.exists():
        config.write_text(config.read_text().replace('autostart=true', 'autostart=false'))
    # This process is managed independently of training by supervisor.
    while True:
        try:
            result = subprocess.run(['vastai', 'stop', 'instance', args.instance,
                                     '--api-key', key], capture_output=True,
                                    text=True, timeout=60)
            print(json.dumps({'event': 'stop_requested', 'time': time.time(),
                              'exit_code': result.returncode,
                              'response': result.stdout.replace(key, '[REDACTED]')[:500]}), flush=True)
        except subprocess.TimeoutExpired:
            print('{"event":"stop_request_timeout"}', flush=True)
        time.sleep(15)


if __name__ == '__main__':
    main()
