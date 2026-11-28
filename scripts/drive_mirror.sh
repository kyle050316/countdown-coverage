#!/usr/bin/env bash
# Mirror the pipeline's local STORE to Google Drive whenever Drive is mounted (it may be mounted
# at any time with `colab drivemount -s <session>`). Started in the background by colab_pipeline.sh.
#
#   bash scripts/drive_mirror.sh loop      # every MIRROR_EVERY seconds [600]
#   bash scripts/drive_mirror.sh once
#   bash scripts/drive_mirror.sh restore   # new VM: copy the Drive mirror back into STORE
#
# Checkpoints: only the checkpoint named by the local latest_checkpointed_iteration.txt (which
# verl writes after a save completes) is copied, and the Drive copy of that file is updated only
# after the copy succeeded, so the mirror always points at a complete checkpoint. Older mirrored
# checkpoints are then removed.
set -uo pipefail
STORE=${STORE:-/content/countdown_store}
DRIVE=${DRIVE_STORE:-/content/drive/MyDrive/countdown_coverage}
EVERY=${MIRROR_EVERY:-600}
mounted() { [ -d "${DRIVE_ROOT:-/content/drive/MyDrive}" ]; }

mirror_once() {
    mounted || return 0
    mkdir -p "$DRIVE" || return 1
    rsync -a --exclude=checkpoints "$STORE/" "$DRIVE/" || return 1
    local run latest k
    for latest in "$STORE"/runs_verl/*/checkpoints/latest_checkpointed_iteration.txt; do
        [ -f "$latest" ] || continue
        run=$(dirname "$(dirname "$latest")"); run=${run#"$STORE"/}
        k=$(tr -dc '0-9' < "$latest")
        [ -n "$k" ] && [ -d "$STORE/$run/checkpoints/global_step_$k" ] || continue
        [ "$(cat "$DRIVE/$run/checkpoints/latest_checkpointed_iteration.txt" 2>/dev/null | tr -dc '0-9')" = "$k" ] && continue
        mkdir -p "$DRIVE/$run/checkpoints"
        if rsync -a "$STORE/$run/checkpoints/global_step_$k" "$DRIVE/$run/checkpoints/"; then
            echo "$k" > "$DRIVE/$run/checkpoints/latest_checkpointed_iteration.txt"
            find "$DRIVE/$run/checkpoints" -maxdepth 1 -name 'global_step_*' ! -name "global_step_$k" -exec rm -rf {} +
            echo "$(date -u +%FT%TZ) mirrored $run checkpoint $k"
        fi
    done
}

case "${1:-loop}" in
    once) mirror_once ;;
    restore)
        mounted || { echo "Drive is not mounted"; exit 3; }
        [ -d "$DRIVE" ] || { echo "no mirror at $DRIVE"; exit 1; }
        mkdir -p "$STORE" && rsync -a "$DRIVE/" "$STORE/" && echo "restored $DRIVE -> $STORE" ;;
    loop)
        while :; do
            mirror_once || echo "$(date -u +%FT%TZ) mirror round failed; retrying next round"
            sleep "$EVERY"
        done ;;
    *) echo "usage: drive_mirror.sh loop|once|restore"; exit 2 ;;
esac
