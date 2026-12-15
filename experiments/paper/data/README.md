# Archived measurements

The [analysis and plotting scripts](../../README.md) use the tables in this directory. The subdirectories preserve the measurements behind those tables.

## Countdown

The [GRPO](grpo400/full_history.csv), [Frequency](frequency400/full_history.csv) and [Constrained](constrained400/full_history.csv) histories contain the W&B scalar exports for Qwen2.5-3B-Instruct, seed 0. Each has an initial evaluation and 400 updates. Blank cells indicate fields that were not recorded at that step.

Use `_step` to align the histories with [train.csv](train.csv) and [dev.csv](dev.csv). Training accuracy is `train_div/q`, and token entropy is `actor/entropy`. Constrained appears as `Adaptive` in the tables. Its `weight` and `ema` columns correspond to `train_div/lambda` and `train_div/q_ema`.

Validation runs every 25 updates. Accuracy is `val-core/countdown_coverage/acc/mean@16`, and D16 is `val-aux/countdown_coverage/div_D16/mean@16`. The [test table](test.csv) reports separate held-out evaluations. The [entropy baseline](entropy400/) also includes per-draw scores.

## Categorical policies

[Seed trajectories](categorical/seed_mean_trajectories.csv) average over tasks within each seed, method and initialization. Balanced runs use 30 tasks and concentrated runs use 20. The [matched comparison](toy_matched.csv) uses only the 20 multi-class tasks for both settings.

[Feedback](categorical/feedback.csv) records the three singleton methods. Updates are indexed from 0 to 2999. The trajectory at step 3000 is the policy after the final update.

## Flat and factorized policies

[Trajectories](factorized/trajectories.csv) record every 100th step. [Per-run results](factorized/per_run.csv) give checkpoints at 3000 and 10000 updates from the same runs. To reproduce [Table 5](factorized.csv), average the 20 sampled seeds within each parameterization, initial dominant share (`rho`) and checkpoint. Seed `-1` denotes deterministic expected updates and is excluded from these averages.
