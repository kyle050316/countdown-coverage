# 实验方案 v2：verl 官方 LoRA GRPO + 覆盖率 reward

状态（2026-11-28）：代码完成；CPU 单元测试和 verl v0.6.1 接口检查已通过（见第 8 节）。**尚未在 GPU 上运行**，文中训练耗时、显存都是待测量的估计。

## 1. 相比 v1 改了什么

| 项目 | v1（`train.py`，旧主线） | v2（本方案） |
|---|---|---|
| 训练框架 | 自写单卡循环 | **verl v0.6.1**，直接调用官方脚本 `examples/grpo_trainer/run_qwen2_5-3b_gsm8k_grpo_lora.sh`，脚本本身不改 |
| 训练算法 | 自写的 REINFORCE 式更新 | **verl 官方 GRPO**（`ALGO=grpo`：优势除以组内标准差、loss 按 token 平均、KL 系数 0.001）；Dr.GRPO（`ALGO=drgrpo`）作为可选对照 |
| 模型 | Qwen2.5-0.5B-Instruct，LoRA 只加在 q/v 上 | **Qwen2.5-3B-Instruct**（主实验，即官方脚本的默认模型）；Qwen3-4B 为可选复现；LoRA rank 64、all-linear（verl 默认） |
| 提示与 reward | 只输出一个表达式，最长 64 token | **TinyZero 提示词**：`<think>` 推理 + `<answer>`，最长 1024 token；reward 为纯 0/1 正确性（不加格式分） |
| warm start | 必须先 SFT（每题只有一个解） | **不做 SFT**。3B 模型在 TinyZero 中能从零学会该任务，也避免了初始化时多样性就已塌缩 |
| 比较的方法 | binary、matched、coverage | 基线：**GRPO**、**GRPO + entropy 奖励**；我们的方法：**coverage**（poster 中的 Frequency-based reward）、**adaptive**（poster 中的 Adaptive balance reward）。四组共用一套配置 |
| 评估 | D_N、pass@N、κ | 在此基础上增加按 K 归一化的覆盖率、按 K 分层、训练过程诊断 |

保持不变的部分：数据划分（2048/128/256）、解类定义（`core.canonical`，按团队决定不做粗化）、严格验证器、测试集解类枚举、`analyze.py` 的配对 bootstrap。

为什么锁定 verl **v0.6.1**：两个方法的 reward 都依赖同组其他回答，而 v0.7 及以后的版本改用 streaming reward loop，每个回答单独打分，reward 函数看不到同组的其他回答。v0.6.1 是最后一个在 driver 上把整批数据交给 `BatchRewardManager` 的版本，同时自带官方的 Qwen2.5-3B LoRA GRPO 脚本。

## 2. 方法

每组 B 个回答（B 即 `rollout.n`，官方值为 5）。对一个正确回答，记 `n_i` 为同组中与它属于同一解类的回答数；错误回答的 reward 一律为 0。

| 方法 | poster 名称 | 正确回答的 reward | 与 binary 相比改了什么 |
|---|---|---|---|
| binary | GRPO 基线 | 1 | — |
| entropy | GRPO + entropy 奖励 | 1 | 只改 `actor.entropy_coeff`：0 → 0.001 |
| **coverage** | Frequency-based reward | 1 − α·(B−1)/(B−2) · (n_i−1)/(B−1)，α=1 | 只改 reward |
| **adaptive** | Adaptive balance reward | λ + 1{n_i = 1}，λ 随训练准确率调整 | 只改 reward |
| passk2、invfreq | 可选消融，不在主矩阵中 | 见 `verl_ext/countdown_reward.py` | 只改 reward |

reward 默认为纯 0/1。设 `FORMAT_SCORE=0.1` 可以改回 TinyZero 的 0 / 0.1 / 1.0 三档，四组会一起改变。

### 2.1 与 poster 是否一致

- **coverage 与 Frequency-based reward 一致。** poster 写的 reward 是 `1{y_j∈G}(1 − (n_j−1)/(B−1))`，随后用"corrected group advantages"，即 `B/(B−1)(c−c̄) − B/(B−2)(ℓ−ℓ̄)`。代码把这个修正直接写进了 reward：verl 减去组均值之后，得到的正好是 poster 修正优势的 (B−1)/B 倍；官方 GRPO 再除以标准差后，两者完全相同（`test_proportional_to_original_coverage_advantage`）。**注意：** 如果把 poster 上那行 reward 原样交给 verl、不做修正，得到的就是有偏的 naive 版本。
- **adaptive 与 Adaptive balance reward 一致。** 错误回答为 0，重复的正确回答为 λ，唯一的正确回答为 λ+1。λ 的更新规则与 round2 分支 `round2/rewards.py` 相同：
  - λ 初始为 1，上限 5；
  - 每个训练 batch 之后更新：`ema = 0.9·ema + 0.1·q`，`λ ← clip(λ + 0.05·(q_min − ema)/max(q_min, 0.05), 0, 5)`。准确率低于目标时 λ 增大，高于目标时 λ 减小。
  - q_min 也沿用 round2 的规则：`q_ref = max(初始训练准确率, binary 训练末段准确率)`，`q_min = q_ref − min(0.02, 0.1·q_ref)`，由 `verl_ext/calibrate_qmin.py` 根据 binary run 计算。

  与 round2 有两处不同：
  1. round2 直接把 reward 当作更新权重，不做中心化（即 PDF 的原始更新）；这里 reward 会经过 verl 的 GRPO 归一化，这与"四组只换 reward"的原则一致。只减组均值（`ALGO=drgrpo`）时仍然无偏，目标变为 D_{B−1}（见 2.3）；破坏无偏性的是除以标准差。
  2. round2 从 16 个样本里取 8 个的子集，对"是否唯一"求平均；这里 B=5，直接用组内是否唯一，也就是 poster 上的公式。当子集大小等于 B 时，两者完全相同（有测试）。
- **invfreq 不是你们的方法。** 它是我之前加的逆频率启发式（正确回答得 1/n_i），与 adaptive 不同，现在降为可选消融。

### 2.2 官方 GRPO 下各方法的实际信号

优势为 `(reward − 组均值)/(组标准差 + 1e-6)`。B=5 的例子如下，其中 a、b、c 为不同解类，"错"为错误回答：

| 组内情况 | binary / entropy | coverage | adaptive（λ=1） | adaptive（λ=3） |
|---|---|---|---|---|
| a, a, b, 错, 错 | .73, .73, .73, −1.10, −1.10 | .45, .45, **1.19**, −1.04, −1.04 | .24, .24, **1.43**, −.96, −.96 | .53, .53, **1.07**, −1.07, −1.07 |
| 3 个 a + 2 个 b（全对） | 全为 0 | a −.73，b **+1.10** | 全为 0 | 全为 0 |
| a, b, c, 错, 错 | .73×3，−1.10×2 | 同 binary | 同 binary | 同 binary |
| 4 个 a + 1 个错 | a +.45，错 −1.79 | **全为 0** | 同 binary | 同 binary |

从表中可以看出：

- 组内没有重复解类时，三种 reward 的信号完全一样。差别只出现在有重复的组里。
- **两个方法是互补的。**
  - coverage 在全对的组里也会推动少见的解类，但在"4 个 a + 1 个错"这类组里不再推动准确率（∂J/∂p = 1 − p）。
  - adaptive 始终保留准确率信号，但只有当组里同时出现唯一解和重复解时，才产生多样性信号。
- 标准差归一化不受组内 reward 的仿射变换影响，但 λ 改变了不同取值之间的相对间距，所以 λ 仍然有效：λ 越大，adaptive 越接近 binary。
- entropy 组提高的是 token 级别的熵。它能否带来解类层面的多样性，正是对照要回答的问题。0.001 取自 verl 的 LoRA 调优示例（`examples/tuning/*/qwen2-*_grpo-lora_*`）。

### 2.3 Dr.GRPO 下（可选对照）

`ALGO=drgrpo` 时优势为 `reward − 组均值`，此时 `E[A_j ∇log π(y_j)] = (B−1)/B · ∇J`：

- binary 对应 J = q；
- coverage 对应 J = q − (α/2)Σp_i²，α=1 时等于 D₂/2；
- passk2 对应 J = q − q²/2。

- adaptive（每轮内 λ 固定）：PDF 的原始更新（不减基线）对 ∇[D_B/B + λq] 无偏；减去组均值后，对 (B−1)/B · ∇[D_{B−1}/(B−1) + λq] 无偏。也就是说，中心化本身不破坏无偏性，只是把目标从 D_B 换成 D_{B−1}（B=5 时为 D₄）。原因是对 k≠j，只有 y_k 的"是否唯一"会依赖 y_j。

`test_verl_ext.py` 对以上各项都做了穷举验证，误差小于 1e-8：binary、coverage、passk2 在 0/1 和三档两种 reward 下都验证了，adaptive 在 0/1 reward 下验证了原始更新和中心化两种情况。传统 GRPO 再除以组内标准差后，这些关系都不成立。invfreq 在任何设置下都是启发式。

## 3. 配置：官方脚本，外加以下追加参数

`scripts/train_verl.sh` 原样运行 verl 官方脚本，并把下列参数追加在末尾。Hydra 对重复的键取最后一个值，已用 hydra-core 1.3.2 验证。其余参数全部沿用官方脚本或 verl 默认值。

| 参数 | 官方 / 默认值 | v2 | 原因 |
|---|---|---|---|
| `data.train_files` / `val_files` | gsm8k | `data_verl/{train,val}.parquet` | 任务数据 |
| `actor_rollout_ref.model.path` | Qwen/Qwen2.5-3B-Instruct | 本地固定 revision 的快照（模型相同） | 可复现 |
| `reward_model.reward_manager` | naive | **batch** | 组内 reward 需要一次看到整批数据（verl 内置的 manager） |
| `custom_reward_function.path/name` | 无 | `verl_ext/countdown_reward.py`、`<method>_reward` | 实验变量 |
| `+custom_reward_function.reward_kwargs.qmin` | 无 | 仅 adaptive 组设置 | λ 的准确率目标 |
| `actor.entropy_coeff` | 0 | 仅 entropy 组设为 0.001 | 熵奖励基线 |
| `actor.optim.lr` | 3e-6 | **6e-6**（第二轮，四个方法相同；run 名带 `_lr6e-6`） | 第一轮 binary 用 3e-6 训了 400 步，开发集准确率在第 250 步前几乎不动，到第 400 步仍在快速上升。verl 的 LoRA 文档建议 LoRA 的学习率比全参微调（1e-6）高一个数量级。第一轮 binary 的 3e-6 结果保留，作为参照 |
| `data.shuffle` / `data.seed` | False / 无 | True / 0, 1, 2 | 重复实验需要不同的数据顺序；同一 seed 下各方法的顺序相同 |
| `trainer.total_training_steps` | 无（total_epochs=15，约 1920 步） | **400**（单卡预实验见 5.1） | 预算：约 3.1 个 epoch，每个 run 生成 3.2 万个回答 |
| `trainer.save_freq` | 20 | 50，只保留最新一个 checkpoint | 断点续训；磁盘（每个 FSDP checkpoint 都含完整底模） |
| `trainer.val_before_train` / `test_freq` / `val_files` | False / 5 / gsm8k | True / 25 / 开发集 64 题 | 训练过程监控 |
| `rollout.val_kwargs` | greedy，n=1 | 温度 1，n=16 | 验证时同时得到准确率和多样性 |
| `trainer.rollout_data_dir` / `validation_data_dir` | 无 | run 目录 | 训练诊断 |
| `n_gpus_per_node` / `rollout.tensor_model_parallel_size` / micro batch | 2 / 2 / 40 | 按硬件设置 | 只影响硬件利用，不改变更新 |
| Qwen3-4B：`+data.apply_chat_template_kwargs.enable_thinking=False` | 无 | 仅在 Qwen3 时设置 | TinyZero 提示词自带 `<think>` |
| Dr.GRPO 三个开关 | token-mean / KL True / 除以 std | 仅 `ALGO=drgrpo` 时改 | 可选对照 |

沿用不变的关键值：

- 每步 16 题 × n=5，`ppo_mini_batch_size=16`（一批数据恰好更新一次，严格 on-policy）；
- lr 3e-6；clip 0.2；温度 1、top_p 1、top_k −1；验证每 5 步一次，greedy，n=1；
- 优势除以组内标准差、loss 按 token 平均、KL 系数 0.001（low_var_kl）。

LoRA 下参考模型就是关闭 adapter 的同一个模型，不额外占显存，但每步多一次前向。

adaptive 的 λ 保存在 reward 模块的进程内状态中，所以：

- **必须保持 `reward_model.launch_reward_fn_async=False`（默认值）**；
- 不支持从中途 checkpoint 恢复 λ。

使用 `ALGO=drgrpo` 时不要打开 `use_dynamic_bsz`：v0.6.1 的 `seq-mean-token-sum-norm` 会按 micro batch 大小缩放 loss，开启后每条序列的权重会随所在 micro batch 变化。

## 4. 环境

推荐 2×A100/H100 80GB 或 2×L40S 48GB（官方脚本按 2 卡、TP=2 编写）。单张卡用 `NGPUS=1 TP=1`，见 5.1。RTX 5090 与下面镜像的兼容性尚未验证。

```bash
# 镜像（verl v0.6.1 文档推荐的 vLLM 镜像）
docker run --gpus all --shm-size=10g -it -v $PWD:/workspace verlai/verl:app-verl0.5-transformers4.55.4-vllm0.10.0-mcore0.13.0-te2.2 bash
cd /workspace && git clone https://github.com/kyle050316/countdown-coverage.git && cd countdown-coverage
python3 -m unittest -v test_verl_ext          # CPU 测试
bash scripts/setup_verl.sh --models           # verl v0.6.1 (d62da49) + 模型快照 + data_verl/ + 环境锁定文件
```

固定版本：verl `d62da4950573d7a4b7ef2362337952e7ab59e78d`；Qwen2.5-3B-Instruct `aa8e7253…`；Qwen3-4B `1cfa9a72…`（完整哈希见 `verl_ext/task.py`）。仓库路径中不能有空格（官方脚本不加引号地展开参数）。wandb 默认为 offline 模式，需要在线同步时设 `WANDB_MODE=online`。

## 5. 实验步骤

**阶段 1：初始模型探测**（val 集 128 题 × 16 个样本）

```bash
SPLIT=val SAMPLES=16 bash scripts/eval_verl.sh initial
```

记录 q、格式率和 D₂…D₁₆。预先声明的规则：

- 不论 q 多低，都不做针对某个方法的处理；
- 如果 binary 训练到第 50 步时，rollout 准确率仍接近 0，就停下讨论，并对所有方法统一处理（例如统一打开 `FORMAT_SCORE=0.1`）。

**阶段 2：20 步试跑**（结果不用于结论）

```bash
TOTAL_STEPS=20 SAVE_FREQ=-1 RUN_SUFFIX=_profile bash scripts/train_verl.sh coverage 0
```

取 `train.log` 中 `timing_s/step` 第 6–20 步的中位数 t。出现 OOM 时先调小 `MICRO`。

**阶段 3：主实验**（4 个方法 × 3 个 seed；每个 seed 都按 binary → coverage → adaptive → entropy 的顺序跑）

binary 必须最先跑，因为 adaptive 的 q_min 要用 binary 的结果来校准：

```bash
seed=0
bash scripts/train_verl.sh binary $seed
QMIN=$(python3 -m verl_ext.calibrate_qmin runs_verl/qwen25_3b_grpo_binary_s${seed}/reward_log.jsonl | python3 -c 'import json,sys; print(round(json.load(sys.stdin)["q_min"], 4))')
echo "seed $seed q_min=$QMIN" | tee -a runs_verl/qmin_declared.txt     # 在开跑 adaptive 之前记录
bash scripts/train_verl.sh coverage $seed
QMIN=$QMIN bash scripts/train_verl.sh adaptive $seed
bash scripts/train_verl.sh entropy $seed
```

每个 run 会生成 `runs_verl/<run>/`，其中包含：

- `launch.txt`：commit 和全部追加参数；
- `train.log`；
- `reward_log.jsonl`：每步的 q、碰撞率、唯一解比例，adaptive 组还有 λ 和 EMA；
- `rollouts/`；
- `final_adapter/`。

**阶段 4：终点评估**（预先声明使用最后一步；test 集 256 题 × 64 个样本，seed 1000，温度 1）

```bash
bash scripts/eval_verl.sh initial
for m in binary coverage adaptive entropy; do bash scripts/eval_verl.sh qwen25_3b_grpo_${m}_s${seed}; done
python3 analyze.py compare --classes data/test_classes.jsonl --out eval_verl/compare_s${seed}.json \
  --files eval_verl/qwen25_3b_grpo_{binary,coverage,adaptive,entropy}_s${seed}_test_n64.jsonl
```

`analyze.py` 以第一个文件（binary）为参照，在以下子集中报告配对差值和 95% bootstrap CI：

- full；
- K≥2；
- 预先固定的分层：K=1（38 题）、K=2–7（101 题）、K≥8（117 题）；
- 各方法共同 C≥2 的子集（用于 κ）。

报告的指标：q、D₂、D₁₆、D₃₂、pass@16、pass@32、unique、cover16/32（即 D_N/min(K,N)）、found_frac（unique/K）、长度、无效率、截断率。

**阶段 5：可选扩展**（只有在主实验完成后才做，且事先声明）

- `ALGO=drgrpo` 下的 binary 与 coverage；
- passk2、invfreq 消融；
- `ALPHA=0.5` 的 coverage；
- Qwen3-4B 复现（`MODEL=qwen3_4b`）；
- `ROLLOUT_N=8`。

### 5.1 当前预实验：单张 A100、24 小时、seed 0

四个方法用同一个 seed、同一个步数，每训完一个就立刻评估，顺序为 binary → coverage → adaptive → entropy。

以下耗时都是猜测，以试跑实测为准：

- 单步约 35–50 秒（带 KL，entropy 组还要多算一次熵）；
- 每次 test 评估约 15–25 分钟。

| 阶段 | 内容 | 估计用时 |
|---|---|---|
| 0 | docker、`setup_verl.sh --models`、CPU 测试 | 0.5–1 h |
| 1 | 初始模型在 val 上探测 | ~5 min |
| 2 | 20 步试跑，测单步耗时 t 和显存 | ~20 min |
| 3 | 4 个 run，每个训练完立即评估 | 约 16 h + 1.5 h |
| 4 | 初始模型 test 评估，`analyze.py compare` | ~25 min |

**步数：** 试跑之后、正式开跑之前确定，S = 14400 / t，向下取整到 50 的倍数，最多 400。例如 t=36 秒时 S=400，t=48 秒时 S=300。确定后写进笔记，之后补 seed 时照此执行。

**单卡设置**（只影响梯度累积次数，不改变更新本身）：

- 80GB：`NGPUS=1 TP=1 MICRO=16`；
- 40GB：`NGPUS=1 TP=1 MICRO=8`，并追加 `actor_rollout_ref.rollout.gpu_memory_utilization=0.5`；
- 可选：追加 `trainer.test_freq=20` 以减少验证次数，验证不影响训练。

```bash
export NGPUS=1 TP=1 MICRO=16
SPLIT=val SAMPLES=16 bash scripts/eval_verl.sh initial
TOTAL_STEPS=20 SAVE_FREQ=-1 RUN_SUFFIX=_profile bash scripts/train_verl.sh coverage 0
export TOTAL_STEPS=400          # 按上面的公式替换
bash scripts/train_verl.sh binary 0 trainer.test_freq=20 && bash scripts/eval_verl.sh qwen25_3b_grpo_binary_s0
QMIN=$(python3 -m verl_ext.calibrate_qmin runs_verl/qwen25_3b_grpo_binary_s0/reward_log.jsonl | python3 -c 'import json,sys; print(round(json.load(sys.stdin)["q_min"], 4))')
echo "seed 0 q_min=$QMIN steps=$TOTAL_STEPS" | tee -a runs_verl/qmin_declared.txt
bash scripts/train_verl.sh coverage 0 trainer.test_freq=20 && bash scripts/eval_verl.sh qwen25_3b_grpo_coverage_s0
QMIN=$QMIN bash scripts/train_verl.sh adaptive 0 trainer.test_freq=20 && bash scripts/eval_verl.sh qwen25_3b_grpo_adaptive_s0
bash scripts/train_verl.sh entropy 0 trainer.test_freq=20 && bash scripts/eval_verl.sh qwen25_3b_grpo_entropy_s0
bash scripts/eval_verl.sh initial
```

只有一个 seed 时，结果只能算初步：`analyze.py` 的 CI 只反映题目抽样的随机性，而第 6 节的判定标准要求至少 2 个 seed。

### 5.2 在 Colab 上运行：断点续训与 W&B 监控

Colab 没有 docker，VM 会话也有时长上限，因此用 `scripts/colab_pipeline.sh` 一键运行 5.1 的流程：

- **存储。** 所有需要在 VM 回收后保留的内容都放在 Google Drive 的 `STORE=/content/drive/MyDrive/countdown_coverage` 下：run 目录（含 verl checkpoint）、reward 日志、rollouts、评估结果、`decisions.json`（声明的步数和 q_min）和 `logs/ledger.jsonl`（各阶段耗时，跨会话累计）。
- **断点。** verl 每 50 步保存一次完整 checkpoint，包括模型、优化器、调度器、随机数状态和数据加载进度。VM 回收后，新开会话、挂载 Drive，然后执行**同一条命令**：已完成的阶段会跳过；中断的 run 用 verl 的 `resume_mode=auto` 从最近的 checkpoint 继续，reward 模块同时恢复步数计数和 adaptive 的 λ/EMA。如果在第一个 checkpoint 之前就中断，该 run 从头重跑。
- **每个新会话都要由人完成的两步：**
  1. `colab drivemount -s <会话名>`；
  2. 在 VM 上执行 `wandb login`。

  流水线会先跑探测和 20 步试跑；正式训练前如果 W&B 还没登录，会最多等待 120 分钟。
- **没有 Drive 时。** 把 `STORE` 设为 VM 本地路径（如 `/content/countdown_store`），并设 `REQUIRE_WANDB=0`。每完成一个阶段，结果（不含 checkpoint）会打包到 `/content/sync/<阶段>.tgz`；在本机运行 `scripts/colab_sync.sh`，会定时下载这些包并写出 `status.txt`。VM 被回收后，在新会话里先运行 `scripts/colab_restore.sh` 把这些结果传回去，再重新运行流水线。正在进行的那个 run 会从头开始，因为它的 checkpoint 在旧 VM 的磁盘上。W&B 离线日志保存在各个 run 目录的 `wandb/` 下，之后可以用 `wandb sync` 补传。
- **之后再接 Drive。** STORE 在 VM 本地时，流水线会在后台运行 `scripts/drive_mirror.sh`：每 10 分钟检查一次，一旦 Drive 已挂载（随时可以执行 `colab drivemount -s <会话名>`），就把 STORE 同步到 `MyDrive/countdown_coverage`，其中包括每个 run 最新的**完整** checkpoint（只有在 checkpoint 复制成功后，Drive 上的 `latest_checkpointed_iteration.txt` 才会更新）。新 VM 上挂载 Drive 后重跑流水线，会先自动把镜像恢复到同一本地路径，中断的 run 从 checkpoint 继续。
- **预算。** 默认 `BUDGET_HOURS=36`。开始每个正式 run 之前，会用"已用时间 + 预计用时"检查是否超预算，超出就停止，不会开始新的 run。
- **多台 VM 并行。** 每台 VM 用自己的 `METHODS`，例如一台 `METHODS="binary adaptive"`（adaptive 的 q_min 来自 binary，必须在同一台、并且排在 binary 后面），另一台 `METHODS=coverage`，再一台 `METHODS=entropy`。新 VM 先用 `scripts/colab_restore.sh` 传回已完成的阶段（探测、试跑、初始模型评估和 `decisions.json`），保证所有 VM 用同一个声明好的步数。每台 VM 的 Drive 镜像要用不同的文件夹（`DRIVE_STORE=/content/drive/MyDrive/countdown_coverage/vm1`、`.../vm2`），否则 `decisions.json`、`logs/ledger.jsonl` 这类同名文件会互相覆盖；新 VM 接替某台 VM 时，用它的那个文件夹恢复。
- **顺序。** 初始模型的 test 评估（256 题 × 64 个样本，约 20 分钟）放在正式训练之前，作为所有方法的共同参照，这样即使会话在最后一个 run 中途结束，参照也已经有了。每个方法评估完后，都会刷新一次配对比较 `eval_verl/compare_s<seed>.json`（参照为 binary）。

**W&B 中的指标**（project `countdown_coverage`；每个 run 的每次尝试是一个 W&B run，按 run 名称分组）：

- 开发集（每 25 步一次，训练开始前也做一次；64 题 × 16 个样本，温度 1）：
  - `val-core/countdown_coverage/acc/mean@16`：准确率；
  - `.../acc/best@16/mean`：pass@16；
  - `val-aux/countdown_coverage/div_D4|div_D8|div_D16|div_unique/mean@16`：期望的不同正确解类数。
- 每步训练 batch：
  - `train_div/q`、`train_div/unique_per_group`、`train_div/collision`、`train_div/singleton_frac`；
  - adaptive 组另有 `train_div/lambda` 和 `train_div/q_ema`。
- verl 自带的指标：`critic/score/mean`（平均 reward）、`actor/entropy`、`response_length/mean`、`timing_s/step`。
- test 集评估的汇总（256 题 × 64 个样本）记为 `<run>-test` 这个 W&B run 的 summary。

## 6. 假设与判定标准（事先声明）

- **H1（coverage）**：相对 binary，D₁₆ 和 D₃₂ 都提高，q 下降不超过 0.01。要求各 seed 均值差大于 0，并且至少 2 个 seed 的配对 CI 下界大于 0；q 差值的 CI 下界需大于 −0.01。准确率条件不满足时，如实报告 Pareto 取舍，不宣称成功。
- **H2（adaptive）**：相对 binary，判定标准与 H1 相同。另外报告训练准确率是否维持在 q_min 附近，以及 λ 的轨迹。
- **H3（与熵奖励对比）**：coverage 或 adaptive 相对 entropy，在 q 相当时 D₁₆、cover16 更高。这说明解类层面的多样性不能靠一般的熵奖励得到。
- **描述性比较**：coverage 与 adaptive 之间的准确率和覆盖率取舍（见 2.2 的互补性）；共同 C≥2 子集上的 κ；K 分层。

另外报告：

- 每个 seed 的结果，以及各 seed 的均值和标准差（bootstrap CI 只反映题目抽样的随机性，不反映训练 seed 的随机性）；
- 训练曲线：q、每组不同解类数（来自 `rollout_stats`）、val 准确率（greedy，来自 verl 日志），adaptive 还要报告 λ；
- 实际生成的 token 数和耗时。

test 集只在终点使用一次，不得用来选温度、步数、α、λ 参数或 seed。

## 7. 预算（估计，待第 2 阶段实测）

- 训练：每个 run S 步 × 80 个回答；每个 seed 4 个 run。
- 评估：每次 1.6 万个回答，需另行测速；每个 seed 4 次，外加 1 次初始模型。
- 磁盘：每个 run 约保留 1 个 FSDP checkpoint（含底模，十几 GB），外加 adapter（约 0.2–0.5 GB）和 rollouts（几十 MB）。训练完成后可以删掉 `checkpoints/`，只保留 `final_adapter/`。

## 8. 已完成的验证（CPU，未运行 GPU）

- `python -m unittest test_verl_ext`：23 项全部通过（包括 adaptive 在原始更新和中心化下的穷举无偏性检验、开发集监控、W&B 记录和断点恢复）。覆盖以下内容：
  - 0/1 与三档 reward；各方法 reward 的取值；
  - coverage 与 poster 修正优势成正比；
  - adaptive 的 λ+1 / λ / 0 打分、λ 的升降和上限、验证 batch 不更新 λ、与 round2 公式一致、q_min 校准；
  - batch 顺序被打乱后能否正确还原分组；验证集退化为准确率；组大小异常时报错；
  - Dr.GRPO 下的穷举无偏性；invfreq 有偏；
  - rollout 统计；adapter 前缀清理；按 K 归一化的指标。
- 用 verl v0.6.1 的真实代码做了接口检查（脚本没有提交，属于一次性检查）：
  - `RLHFDataset` 能读取 `data_verl`：Qwen2.5 的提示约 126 token，Qwen3 的 `enable_thinking=False` 模板生效；
  - `load_reward_manager` 加上 `BatchRewardManager` 能调用全部 reward；
  - adaptive 的 λ 在训练 batch 之后更新；验证用的 reward manager 共享同一个模块，不会改动 λ；
  - reward 写在每条回答的最后一个 token 上；
  - 开发集每题 16 个样本时，verl 的 `process_validation_metrics` 能正确汇总 `acc` 和 `div_*`，验证不改动 λ；
  - `compute_grpo_outcome_advantage` 在两种设置下分别等于 (reward − 均值)/(标准差 + 1e-6) 和 reward − 均值。
- 训练脚本空跑检查：entropy 组最终 `entropy_coeff=0.001`；adaptive 组带上 qmin，不给 QMIN 时会拒绝启动。
- **尚未验证**：GPU 训练、vLLM 能否加载 verl 保存的 LoRA（`eval_vllm.py` 会检查键名和 lora_alpha），以及吞吐和显存。

## 9. 已知限制

- 主实验用官方 GRPO，coverage 的梯度不是 D₂/2 的无偏估计。如果要论证"无偏估计本身有效"，需要跑 `ALGO=drgrpo` 对照。
- adaptive 的 q_min 来自 binary 在 T=1 下的训练 rollout 准确率，这是训练目标，不保证 test 集准确率。λ 长时间停在上限 5 时，报告为"目标未达到"。
- vLLM 采样与 FSDP 重算 logprob 之间有数值差异，官方默认不做修正（`rollout_correction` 关闭）。
- v0.6.1 的 vLLM 采样 seed 固定为 0，无法通过配置修改。不同 seed 之间的差异来自数据顺序（`data.seed`）和非确定性的计算核。
- 提示词去掉了 TinyZero 的 assistant 预填；验证器比 TinyZero 更严格（第 1 节）。
- 解类按现有规范化定义（只合并 +、× 的交换律和结合律）。结论只在这个定义下成立。

## 10. 与旧结果的关系

分支 `experiments/2026-11-08-coverage-grpo` 上的 0.5B 结果（各 3 个 seed）：

- test 上 q 只有 3–4%；
- 训练后 binary 的 D₃₂ 约为 0.047，coverage 约为 0.143，但 seed 间标准差约 0.10；
- 两者都低于 warm start 初始模型的 0.279。

也就是说，在模型几乎不会做这个任务时，RL 主要在压缩多样性。这正是 v2 换用 3B 模型并取消单解 SFT 的原因。

分支 `experiment/round2-adaptive-singleton` 是 adaptive 方法在 1.5B 上的原始实现。v2 沿用了它的 λ 规则和 q_min 规则（2.1 节）。旧代码（`train.py` 等）仍然保留，作为 0.5B 的对照。
