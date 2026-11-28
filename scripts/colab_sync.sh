#!/usr/bin/env bash
# Run on YOUR machine: copy the stage packs that colab_pipeline.sh writes to /content/sync on the
# VM, unpack them into LOCAL/store, and save a progress report to LOCAL/status.txt.
#
#   SESSION=countdown-a100 LOCAL=./colab_results bash scripts/colab_sync.sh [INTERVAL_S [ROUNDS]]
#
# INTERVAL_S [1200] between rounds; ROUNDS [0 = until the pipeline has finished].
# If the colab CLI fails with CERTIFICATE_VERIFY_FAILED, export SSL_CERT_FILE to certifi's bundle.
set -uo pipefail
SESSION=${SESSION:-countdown-a100}
LOCAL=${LOCAL:-colab_results}
INTERVAL=${1:-1200}
ROUNDS=${2:-0}
mkdir -p "$LOCAL/packs" "$LOCAL/store"
round=0
while :; do
    round=$((round + 1))
    list=$(colab ssh -s "$SESSION" -- 'ls /content/sync 2>/dev/null' </dev/null 2>/dev/null | tr -d '\r' | grep '\.tgz$' || true)
    for f in $list; do
        if [ "$f" = state.tgz ] || [ ! -f "$LOCAL/packs/$f" ]; then
            if colab download -s "$SESSION" "/content/sync/$f" "$LOCAL/packs/$f.part" </dev/null >/dev/null 2>&1; then
                mv "$LOCAL/packs/$f.part" "$LOCAL/packs/$f"
                tar -xzf "$LOCAL/packs/$f" -C "$LOCAL/store" && echo "$(date -u +%FT%TZ) synced $f"
            else
                rm -f "$LOCAL/packs/$f.part"; echo "$(date -u +%FT%TZ) download failed: $f"
            fi
        fi
    done
    colab ssh -s "$SESSION" -- 'bash /content/countdown-coverage/scripts/colab_status.sh' </dev/null \
        > "$LOCAL/status.txt" 2>&1 || echo "$(date -u +%FT%TZ) status unavailable (session gone?)"
    if [ -f "$LOCAL/store/logs/final.done" ] || [ -f "$LOCAL/packs/final.tgz" ]; then echo "pipeline finished"; exit 0; fi
    [ "$ROUNDS" = 0 ] || [ "$round" -lt "$ROUNDS" ] || exit 0
    sleep "$INTERVAL"
done
