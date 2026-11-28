#!/usr/bin/env bash
# Run on YOUR machine after a VM was lost (or to seed a second VM): upload what colab_sync.sh saved
# in LOCAL/store to a NEW session's STORE, so that colab_pipeline.sh skips finished stages there.
# A run that was in progress restarts from step 0 (its checkpoints were on the old VM's disk).
#
#   SESSION=countdown-a100 LOCAL=./colab_results bash scripts/colab_restore.sh
#
# `colab upload` rejects large files (HTTP 400) and can exit 0 anyway, so the pack is sent in
# PART_MB pieces and its checksum is verified on the VM before anything is extracted.
set -Eeuo pipefail
SESSION=${SESSION:-countdown-a100}
LOCAL=${LOCAL:-colab_results}
STORE=${STORE:-/content/countdown_store}
PART_MB=${PART_MB:-40}
[ -d "$LOCAL/store" ] || { echo "nothing to restore in $LOCAL/store"; exit 1; }
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT
COPYFILE_DISABLE=1 tar -czf "$TMP/store.tgz" -C "$LOCAL/store" .
SUM=$(shasum -a 256 "$TMP/store.tgz" | cut -d' ' -f1)
(cd "$TMP" && split -b "${PART_MB}m" store.tgz part_)
REMOTE=/content/store_restore_parts
colab ssh -s "$SESSION" -- "rm -rf $REMOTE && mkdir -p $REMOTE" </dev/null
for p in "$TMP"/part_*; do
    colab upload -s "$SESSION" "$p" "$REMOTE/$(basename "$p")" </dev/null | tail -1
done
colab ssh -s "$SESSION" -- "set -e; cat $REMOTE/part_* > /content/store_restore.tgz
    [ \"\$(sha256sum /content/store_restore.tgz | cut -d' ' -f1)\" = $SUM ] || { echo 'checksum mismatch: upload incomplete'; exit 1; }
    mkdir -p $STORE && tar --no-same-owner -xzf /content/store_restore.tgz -C $STORE && rm -rf $REMOTE
    echo \"restored into $STORE:\"; ls $STORE/logs" </dev/null
