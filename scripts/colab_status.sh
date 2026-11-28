#!/usr/bin/env bash
# Short progress report of colab_pipeline.sh, run on the VM (also fetched by colab_sync.sh).
STORE=${STORE:-/content/countdown_store}
python3 - "$STORE" <<'EOF'
import json, re, sys, time
from pathlib import Path
store = Path(sys.argv[1])
print('time', time.strftime('%Y-%m-%d %H:%M:%SZ', time.gmtime()))
done = sorted(p.stem for p in (store / 'logs').glob('*.done'))
print('finished stages:', ', '.join(done) or '-')
ledger = store / 'logs' / 'ledger.jsonl'
if ledger.exists():
    print('used hours: %.2f' % (sum(json.loads(l)['seconds'] for l in ledger.read_text().splitlines() if l.strip()) / 3600))
dec = store / 'decisions.json'
if dec.exists():
    print('decisions:', {k: v for k, v in json.loads(dec.read_text()).items() if k != 'declared_at'})
runs = sorted((store / 'runs_verl').glob('*/train.log'), key=lambda p: p.stat().st_mtime)
if runs:
    log = runs[-1]
    text = log.read_text(errors='ignore')
    steps = re.findall(r'step:(\d+) - ', text)
    t = re.findall(r'timing_s/step:([0-9.]+)', text)
    print(f'latest run: {log.parent.name}  step {steps[-1] if steps else "-"}  last step time {t[-1] if t else "-"} s')
    for key in ('val-core/countdown_coverage/acc/mean@16', 'val-aux/countdown_coverage/div_D8/mean@16',
                'val-aux/countdown_coverage/div_unique/mean@16', 'critic/score/mean', 'actor/entropy',
                'response_length/mean'):
        vals = re.findall(re.escape(key) + r':([-0-9.e]+)', text)
        if vals:
            print(f'  {key}: {vals[-1]}')
    rl = log.parent / 'reward_log.jsonl'
    if rl.exists():
        train = [json.loads(l) for l in rl.read_text().splitlines() if '"train"' in l]
        if train:
            r = train[-1]
            print('  train batch: step %s q=%.3f unique/group=%.2f collision=%.3f%s' % (
                r.get('step'), r['q'], r['unique_per_group'], r['collision'],
                f" lambda={r['lambda']:.3f}" if r.get('lambda') is not None else ''))
    errors = [l for l in text.splitlines()[-200:] if re.search(r'Error|Traceback|OOM|out of memory', l)]
    if errors:
        print('  recent errors:', *errors[-3:], sep='\n    ')
EOF
