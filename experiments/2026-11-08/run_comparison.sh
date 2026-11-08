#!/usr/bin/env bash
# Fixed matrix declared before final held-out evaluation. The budget guard is separate.
set -Eeuo pipefail
cd /workspace/countdown-coverage
root=night_20261108
mkdir -p "$root/eval"
trap 'code=$?; printf "%s\n" "$code" > "$root/main.exit"' EXIT
run() {
    if (( $(date +%s) >= 1794136610 )); then
        echo 'GPU work deadline reached; preserve completed runs.'
        exit 124
    fi
    printf '%s %s\n' "$(date -u +%FT%TZ)" "$1" | tee "$root/current_stage.txt"
    bash run_logged.sh "$@"
}
run night_initial_val eval --init warm_002/final --split val --limit 64 --samples 32 --seed 1000 --out "$root/eval/initial_val.jsonl"
for name in binary_s0 coverage_s0 coverage_s1 binary_s1 binary_s2 coverage_s2; do
    method=${name%_s*}
    seed=${name##*_s}
    run "night_$name" train --init warm_002/final --method "$method" --seed "$seed" \
        --steps 300 --micro 8 --val-every 100 --val-samples 32 --log-samples --out "$root/$name"
done
run night_initial_test eval --init warm_002/final --split test --samples 64 --seed 1000 --out "$root/eval/initial_test.jsonl"
for seed in 0 1 2; do
    for method in binary coverage; do
        name="${method}_s${seed}"
        run "night_test_$name" eval --init "$root/$name/final" --split test --samples 64 \
            --seed "$((1000+seed))" --out "$root/eval/${name}_test.jsonl"
    done
done
date -u +%FT%TZ > "$root/gpu_complete.txt"
