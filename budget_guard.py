"""Stop this instance on deadline, low Codex quota, or loss of the quota heartbeat."""
import argparse
import datetime
import json
import os
import signal
from pathlib import Path
import subprocess
import time


def quota_stop_reason(lease, now, max_age=180):
    if not isinstance(lease, dict) or lease.get('source') != 'codex.get_usage_limits':
        return 'quota_unavailable'
    remaining = lease.get('remaining_percent')
    checked = lease.get('checked_at')
    if not isinstance(remaining, (int, float)) or not 0 <= remaining <= 100:
        return 'quota_unavailable'
    if remaining < 48:
        return 'weekly_remaining_below_48'
    if not isinstance(checked, (int, float)) or not 0 <= now - checked <= max_age:
        return 'quota_heartbeat_expired'
    return None


def halt_experiment():
    # Disable future restart of this one-off queue and guard.
    for name in ('countdown_budget_guard', 'countdown_experiment'):
        config = Path('/etc/supervisor/conf.d') / (name + '.conf')
        if config.exists():
            config.write_text(config.read_text().replace('autostart=true', 'autostart=false'))
    result = subprocess.run(['supervisorctl', 'pid', 'countdown_experiment'],
                            capture_output=True, text=True, timeout=10)
    try:
        pid = int(result.stdout.strip())
        command = Path(f'/proc/{pid}/cmdline').read_bytes()
        if pid > 1 and os.getpgid(pid) == pid and b'night_20261108/run_comparison.sh' in command:
            # Python unwinds its file contexts on SIGINT, closing gzip sample logs.
            os.killpg(pid, signal.SIGINT)
            time.sleep(5)
    except (ValueError, ProcessLookupError, FileNotFoundError):
        pass
    subprocess.run(['supervisorctl', 'stop', 'countdown_experiment'],
                   capture_output=True, text=True, timeout=30)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--deadline', required=True, type=float)
    ap.add_argument('--instance', required=True)
    ap.add_argument('--quota-lease', type=Path,
                    default=Path('/workspace/countdown-coverage/night_20261108/quota_lease.json'))
    args = ap.parse_args()
    if os.environ.get('CONTAINER_ID') != args.instance:
        raise RuntimeError('Refusing to stop an instance other than this container')
    key = os.environ.get('CONTAINER_API_KEY')
    if not key:
        raise RuntimeError('Missing instance-scoped credential')
    print(json.dumps({'event': 'armed', 'instance': args.instance,
                      'weekly_remaining_threshold': 48, 'quota_lease_max_age_seconds': 180,
                      'deadline_utc': datetime.datetime.fromtimestamp(
                          args.deadline, datetime.timezone.utc).isoformat()}), flush=True)
    while True:
        now = time.time()
        try:
            lease = json.loads(args.quota_lease.read_text())
        except (OSError, ValueError):
            lease = None
        reason = 'gpu_deadline' if now >= args.deadline else quota_stop_reason(lease, now)
        if reason:
            event = {'event': 'guard_triggered', 'reason': reason, 'time': now, 'lease': lease}
            print(json.dumps(event), flush=True)
            try:
                (args.quota_lease.parent / 'guard_triggered.json').write_text(json.dumps(event, indent=2))
            except OSError as error:
                print(json.dumps({'event': 'guard_log_error', 'type': type(error).__name__}), flush=True)
            try:
                halt_experiment()
            except Exception as error:
                # Cleanup trouble must never prevent the independent platform Stop.
                print(json.dumps({'event': 'halt_error', 'type': type(error).__name__}), flush=True)
            try:
                exit_marker = args.quota_lease.parent / 'main.exit'
                if not exit_marker.exists():
                    exit_marker.write_text('130\n')
            except OSError as error:
                print(json.dumps({'event': 'exit_marker_error', 'type': type(error).__name__}), flush=True)
            # Allow the already-running local backup monitor to copy the closed logs.
            # If the controller is unavailable, Stop still follows automatically.
            time.sleep(60)
            break
        time.sleep(5)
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
        except Exception as error:
            print(json.dumps({'event': 'stop_request_error', 'type': type(error).__name__}), flush=True)
        time.sleep(15)


if __name__ == '__main__':
    main()
