# GRPO + entropy baseline

Qwen2.5-3B-Instruct, training seed 0, entropy coefficient 0.001, 400 updates.
The [training script](../../../countdown.sh) uses 16 prompts and 5 responses per prompt.

- `full_history.csv` contains all 277 W&B scalar fields. Step 0 is the initial validation. Training runs from step 1 to 400, with validation every 25 steps. Blank cells indicate fields that were not logged at that step. The `Entropy` rows in [train.csv](../train.csv) use `train_div/q` and `actor/entropy`.
- `reward_log.jsonl` contains 400 training records and 17 validation records in execution order. The reward method is `binary`. The entropy term enters the policy loss.
- `test_samples.jsonl` contains the step-400 evaluation at seed 1000, with 64 draws for each of the [256 test problems](../../../../data/test.jsonl). It preserves the [evaluator](../../../../verl_ext/eval_vllm.py) output except for response text. A null signature indicates an incorrect draw. Counts of matching non-null signatures give [entropy_counts.jsonl](../entropy_counts.jsonl).

## Checkpoint 250

Training resumed from checkpoint 250. The history uses the original session through step 250 and the resumed session from step 251 onward, where `_runtime` restarts. The original step-250 validation scored 219/1024, as reported in [dev.csv](../dev.csv). The reward log records the repeat validation at restart (226/1024). Both evaluated the same checkpoint.
