# GRPO and Frequency through step 300

This pilot followed two Qwen2.5-3B-Instruct policies through the first 300 of 600 planned updates (seed 0). Both used a concise arithmetic prompt and a separate validation split. The [400-step experiments](../../README.md) used a different prompt and validation set. This archive contains no step-600 or held-out test results.

## Validation

[validation.csv](validation.csv) contains the initial evaluation and every 25th update for each method. Accuracy is the percentage of correct responses across 64 problems with 16 draws each. D16 is the mean number of distinct correct solution classes per problem.

| Method | Step 300 accuracy | Step 300 D16 |
|---|---:|---:|
| GRPO | 40.8203% | 2.0625 |
| Frequency | 32.1289% | 1.8750 |

The split used the [Countdown source](../../../DATA_PROVENANCE.md) and the existing training tasks. The sampler excluded all original splits, sorted the remaining distinct tasks by numbers and target, and shuffled them with seed 62002026. Validation used the first 64 tasks. [settings.json](settings.json) records the split manifest hash and shared training settings.

## Records

Each method directory contains three files.

- `full_history.csv` holds the scalar fields from the training logs. Step 0 contains validation only. Blank cells indicate unlogged fields. The validation columns used above are `val-core/countdown_coverage/acc/mean@16` (a fraction) and `val-aux/countdown_coverage/div_D16/mean@16`.
- `reward_log.jsonl` preserves the reward records in file order. For training accuracy, use `q` from rows with `kind=train`. Frequency discounts repeated correct solutions, so its mean reward differs from accuracy.
- `checkpoint.json` lists SHA-256 digests for the training package and step-300 checkpoint files. Model weights are excluded.

GRPO reused the first 100 updates of an earlier 1,600-step plan, then continued under the 600-step schedule. It restarted several times from step 200. The history retains the scheduled evaluations at the checkpoints and the final continuation after each. The GRPO reward log omits early validation rows and includes repeated evaluations from interrupted attempts. Use `validation.csv` for the aligned curves.
