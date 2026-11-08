#!/usr/bin/env bash
# Continue the fixed matrix after a wrapper-only failure, with five trained finals preserved.
set -Eeuo pipefail
cd /workspace/countdown-coverage
root=night_20261108
trap 'code=$?; printf "%s\n" "$code" > "$root/main.exit"' EXIT
run() {
    if (( $(date +%s) >= 1794136610 )); then exit 124; fi
    printf '%s %s\n' "$(date -u +%FT%TZ)" "$1" | tee "$root/current_stage.txt"
    bash run_logged.sh "$@"
}
run night_coverage_s2 train --init warm_002/final --method coverage --seed 2 \
    --steps 300 --micro 8 --val-every 100 --val-samples 32 --log-samples --out "$root/coverage_s2"
run night_initial_test eval --init warm_002/final --split test --samples 64 --seed 1000 --out "$root/eval/initial_test.jsonl"
for seed in 0 1 2; do
    for method in binary coverage; do
        name="${method}_s${seed}"
        run "night_test_$name" eval --init "$root/$name/final" --split test --samples 64 \
            --seed "$((1000+seed))" --out "$root/eval/${name}_test.jsonl"
    done
done
date -u +%FT%TZ > "$root/gpu_complete.txt"
