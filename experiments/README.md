# Accuracy and solution coverage

Run all commands from the repository root. Analysis and plotting use archived measurements in `experiments/paper/data/`. Rerunning experiments does not update this directory.

## Paper results

```sh
python3 -m pip install numpy pandas matplotlib
python3 experiments/paper/analyze.py
python3 experiments/paper/figures.py
```

Use Python 3.10+. `analyze.py` computes summary statistics and checks gradient identities and group bounds using the standard library. `figures.py` writes Figures 1–5 to `experiments/paper/figures/`. Labels and annotations may differ from the paper.

- Validation (64 tasks × 16 draws) uses verl's bootstrap with replacement for `pass16`. Test (256 tasks × 64 draws) uses subsets without replacement.
- In `test.csv`, `q` is accuracy and `unique` is D64. `entropy_counts.jsonl` gives correct-class counts per test task for GRPO + entropy.
- In `batch_counts.csv`, `G` counts groups with a repeated correct class (R in Appendix G.1).

## Categorical policies

```sh
python3 experiments/toy/run_experiment.py
python3 experiments/toy/run_singleton.py
python3 experiments/toy/run_factorized.py
```

Run the first two scripts in order. For each initialization, `run_singleton.py` sets the accuracy target two percentage points below the final correctness-only baseline. Table 3 compares steps 300 and 3,000 of the same trajectories across 20 seeds. The third script compares flat and factorized policies over 10,000 updates.

`collision_centered` and `collision_corrected` denote Uncorrected and Frequency. The accuracy multiplier is 0 for `singleton_only`, 1 for `singleton_fixed` and adaptive for `singleton_adaptive` (Constrained). In `synthetic.csv`, `GRPO` denotes categorical Correctness.

## Countdown

Use the [shared training scripts](../scripts/) at commit `070e8f2f` with verl 0.6.1 and vLLM 0.11.0. Use paths without spaces and activate the GPU environment after setup. Evaluate Base once, then run one training method at a time.

```sh
bash scripts/eval_verl.sh initial
bash experiments/countdown.sh entropy
```

| Argument | CSV label | Paper method |
|---|---|---|
| `binary` | GRPO | GRPO |
| `entropy` | Entropy | GRPO + entropy (coefficient 0.001) |
| `coverage` | Frequency | Frequency |
| `adaptive` | Adaptive | Constrained (accuracy target 0.3835) |

Each method starts from Qwen2.5-3B-Instruct and runs 400 updates with 16 prompts and five responses per prompt. The reported entropy run resumed at step 250. Results may vary across GPU and software environments. For a fresh repeat, use `RUN_SUFFIX=_r2 bash experiments/countdown.sh entropy`.

Appendix H uses the 0.5B pilot on branch `experiments/2026-11-08-coverage-grpo` and the 1.5B code in `round2/` at commit `33d2e920`. Only the 0.5B pilot measurements are included here.
