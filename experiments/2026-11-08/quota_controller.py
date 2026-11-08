"""Deliver a fresh Codex tool observation to the independent GPU quota guard.

This helper never queries or estimates account usage and cannot renew an old reading.
The active agent must call get_usage_limits before every invocation.
"""
import argparse
import datetime
import json
from pathlib import Path
import shlex
import subprocess
import time

REMOTE = """import json,sys
from pathlib import Path
value=json.load(sys.stdin)
p=Path('/workspace/countdown-coverage/night_20261108/quota_lease.json')
tmp=p.with_suffix('.tmp')
tmp.write_text(json.dumps(value,indent=2))
tmp.replace(p)
print(json.dumps({'lease_written':True,'checked_at':value['checked_at'],'remaining_percent':value['remaining_percent']}))
"""

ap = argparse.ArgumentParser()
ap.add_argument('--remaining', type=float)
ap.add_argument('--checked-at', type=float)
ap.add_argument('--unavailable', action='store_true')
args = ap.parse_args()
if not args.unavailable:
    assert args.remaining is not None and 0 <= args.remaining <= 100
    assert args.checked_at is not None and 0 <= time.time() - args.checked_at < 30, 'A fresh successful tool reading is required'
else:
    args.remaining = args.checked_at = None
record = {'source': 'codex.get_usage_limits', 'window_duration_mins': 10080,
          'remaining_percent': args.remaining, 'used_percent': None if args.unavailable else 100-args.remaining,
          'checked_at': args.checked_at,
          'checked_at_utc': None if args.unavailable else datetime.datetime.fromtimestamp(args.checked_at,datetime.timezone.utc).isoformat()}
root = Path(__file__).parent
(root/'quota_lease.json').write_text(json.dumps(record,indent=2))
with (root/'quota_history.jsonl').open('a') as f:
    f.write(json.dumps(record)+'\n')
response = subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=15','cis6200-vast',
                           'python3','-c',shlex.quote(REMOTE)],input=json.dumps(record),
                          capture_output=True,text=True,timeout=25)
if response.returncode:
    raise RuntimeError('Remote lease was not renewed; the independent guard will expire it')
print(response.stdout.strip())
