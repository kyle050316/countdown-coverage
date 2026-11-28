#!/usr/bin/env bash
# Run on YOUR machine after a VM was lost: upload what colab_sync.sh saved in LOCAL/store to a
# NEW session's STORE, so that colab_pipeline.sh skips finished stages there. A run that was in
# progress restarts from step 0 (its checkpoints were on the old VM's disk).
#
#   SESSION=countdown-a100 LOCAL=./colab_results bash scripts/colab_restore.sh
set -Eeuo pipefail
SESSION=${SESSION:-countdown-a100}
LOCAL=${LOCAL:-colab_results}
STORE=${STORE:-/content/countdown_store}
[ -d "$LOCAL/store" ] || { echo "nothing to restore in $LOCAL/store"; exit 1; }
TMP=$(mktemp -d)
COPYFILE_DISABLE=1 tar -czf "$TMP/store.tgz" -C "$LOCAL/store" .
colab upload -s "$SESSION" "$TMP/store.tgz" /content/store_restore.tgz </dev/null
colab ssh -s "$SESSION" -- "mkdir -p $STORE && tar --no-same-owner -xzf /content/store_restore.tgz -C $STORE && ls $STORE/logs" </dev/null
rm -rf "$TMP"
