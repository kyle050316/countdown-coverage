# 实验方案 v2：verl 官方 LoRA GRPO + 覆盖率 reward

状态（2026-11-28）：代码完成；CPU 单元测试和 verl v0.6.1 接口检查已通过（见第 8 节）。**尚未在 GPU 上运行**，文中训练耗时、显存都是待测量的估计。

## 1. 相比 v1 改了什么

| 项目 | v1（`train.py`，旧主线） | v2（本方案） |
|---|---|---|
| 训练框架 | 自写单卡循环 | **verl v0.6.1**，直接调用官方脚本 `examples/grpo_trainer/run_qwen2_5-3b_gsm8k_grpo_lora.sh`，脚本本身不改 |
| 模型 | Qwen2.5-0.5B-Instruct，LoRA 只加在 q/v 上 | **Qwen2.5-3B-Instruct**（主实验，即官方脚本的默认模型）；Qwen3-4B 为可选复现；LoRA rank 64、all-linear（verl 默认） |
| 输出格式 | 只输出一个表达式，最长 64 token | **TinyZero 格式**：`<think>` 推理 + `<answer>`，最长 1024 token |
| warm start | 必须先 SFT（每题只有一个解） | **不做 SFT**。3B 模型在 TinyZero 中能从零学会该任务，也避免了初始化时多样性就已塌缩 |
| 与基线的差别 | 优势函数、尺度、归一化方式各不相同 | 所有方法共用一套配置，**只换 reward 函数** |
| 训练算法 | 自写的 REINFORCE 式更新 | **主实验用 verl 官方 GRPO**（`ALGO=grpo`：优势除以组内标准差、loss 按 token 平均、KL 系数 0.001）；Dr.GRPO（`ALGO=drgrpo`）作为可选对照 |
| 多样性基线 | 无 | **passk2**（类无关的 pass@2）、**invfreq**（逆频率启发式） |
| 评估 | D_N、pass@N、κ | 在此基础上增加按 K 归一化的覆盖率、按 K 分层、训练过程诊断 |

保持不变的部分：数据划分（2048/128/256）、解类定义（`core.canonical`，按团队决定不做粗化）、严格验证器、测试集解类枚举、`analyze.py` 的配对 bootstrap。

为什么锁定 verl **v0.6.1**：coverage 的 reward 依赖同组其他回答，而 v0.7 及以后的版本改用 streaming reward loop，每个回答单独打分，reward 函数看不到同组的其他回答。v0.6.1 是最后一个在 driver 上把整批数据交给 `BatchRewardManager` 的版本，同时自带官方的 Qwen2.5-3B LoRA GRPO 脚本。

## 2. 方法

每组 B 个回答（B 即 `rollout.n`，官方值为 5）。对第 j 个回答：

- `f_j`：回答中是否有 `<answer>` 标签；
- `c_j`：是否正确；
- `n_i`：同组中与它属于同一解类的回答数；
- `ℓ_j = (n_i − 1)/(B − 1)`（只对正确回答定义，错误回答记 0）。

所有方法的 reward 形式相同：

```
score_j = 0.1·f_j + 0.9·g_j            # g = c 时就是 TinyZero 的 0 / 0.1 / 1.0 三档
```

| 方法 | g_j | 无偏估计的目标 J |
|---|---|---|
| binary | c_j | q（即 Dr.GRPO / RLOO） |
| **coverage** | c_j − α·(B−1)/(B−2)·ℓ_j | q − (α/2)·Σ_i p_i²；当 α=1 时等于 D₂/2 |
| passk2 | 同 coverage，但把所有正确回答视为同一类 | q − q²/2，即 pass@2/2 |
| invfreq | c_j / n_i | 启发式。E[g] = D_B/B，但它的策略梯度并不是 D_B/B 的梯度 |

verl 采用 Dr.GRPO 设置（`ALGO=drgrpo`，即 `norm_adv_by_std_in_grpo=False`）时，优势为 `A_j = score_j − 组内均值`，于是

```
E[A_j ∇log π(y_j)] = (B−1)/B · ∇( 0.1·P(f=1) + 0.9·J )
```

`test_verl_ext.py` 对 binary、coverage（α=1 和 0.5）、passk2 都做了穷举验证，误差小于 1e-8。同一个测试也确认 invfreq 的梯度**有偏**。

**主实验使用 verl 官方 GRPO（`ALGO=grpo`）。** 此时优势为 `(score − 组均值) / (组标准差 + 1e-6)`，loss 按 token 平均，并带 0.001 的 KL。上面的无偏关系不再成立，四种 reward 都变成了 reward shaping。

- **仍然成立：** 组内没有重复解类时，coverage 和 binary 的优势完全相同。
- **新出现的性质：** 标准差归一化不受组内分数仿射变换的影响。只要一组分数只有两个不同取值、且划分方式相同，不同方法给出的优势就完全一样。所以在官方 GRPO 下，coverage 和 invfreq 只在组内出现至少 3 个不同分值时才有区别，H3 的检验力会变弱。
- **放大效应：** 全对、只是解类频率不同的组会被放大。见下表中 "3a+2b" 一行：Dr.GRPO 下 coverage 给出 −0.12 / +0.18，官方 GRPO 下变成 −0.73 / +1.10。

设计要点：

- **coverage 与 binary 的唯一差别是碰撞项。** 组内正确回答各不相同时，两者打分完全一样。v1 中"标准化 binary"与"未标准化 coverage"尺度不一致的问题因此消失。
- **passk2 是最关键的对照。** 它和 coverage 用的是同一个估计器、同样的尺度，唯一区别是不区分解类。如果 coverage 优于 passk2，就说明区分解类本身有作用，而不只是"对冲式探索"的效果（参见 pass@k 优化一类方法，例如 PKPO）。
- **invfreq 是最直观的多样性 reward。** 它对应 fitness sharing、组内重复惩罚（例如 Song et al. 2025 的 batch exploration）这类思路。它的期望值恰好对应大预算覆盖率 D_B。在 Dr.GRPO 下，如果 coverage 能胜过它，就说明无偏推导确实有价值；在官方 GRPO 下两者更接近（见上文）。
- **J 的已知性质。** ∂J/∂p_i = 1 − p_i，所以当模型集中在某一个解类时，coverage 推动它继续提高准确率的力度会减弱。

B=5 时官方 GRPO 下的优势（a、b 为两个不同解类）：

| 组内情况（B=5） | binary | coverage | passk2 | invfreq |
|---|---|---|---|---|
| a, a, b, 错误（有标签）, 无标签 | .73, .73, .73, −1.00, −1.19 | .46, .46, **1.16**, −.93, −1.16 | .72, .72, .72, −.82, −1.33 | .27, .27, **1.39**, −.85, −1.09 |
| 3 个 a + 2 个 b（全对） | 全为 0 | a −.73，b **+1.10** | 全为 0 | a −.73，b **+1.10** |
| 4 个 a + 1 个错误（有标签） | a +.45，错误 −1.79 | **全为 0** | 全为 0 | a +.45，错误 −1.79 |

同样三组在 Dr.GRPO 下的 coverage 优势：第一行为 .20, .20, .50, −.40, −.50；第二行为 a −.12、b +.18；第三行全为 0。

因此，如果 coverage 导致准确率下降，最先应该观察的是 K=1 分层（见第 5 节）。可选的 α=0.5 臂用来画出准确率和覆盖率之间的取舍曲线。

## 3. 配置：官方脚本，外加以下追加参数

`scripts/train_verl.sh` 原样运行 verl 官方脚本，并把下列参数追加在末尾。Hydra 对重复的键取最后一个值，已用 hydra-core 1.3.2 验证。其余参数全部沿用官方脚本或 verl 默认值。

| 参数 | 官方 / 默认值 | v2 | 原因 |
|---|---|---|---|
| `data.train_files` / `val_files` | gsm8k | `data_verl/{train,val}.parquet` | 任务数据 |
| `actor_rollout_ref.model.path` | Qwen/Qwen2.5-3B-Instruct | 本地固定 revision 的快照（模型相同） | 可复现 |
| `reward_model.reward_manager` | naive | **batch** | 组内 reward 需要一次看到整批数据（verl 内置的 manager） |
| `custom_reward_function.path/name` | 无 | `verl_ext/countdown_reward.py`、`<method>_reward` | 实验变量 |
| `actor.loss_agg_mode` | token-mean | 主实验不改；`ALGO=drgrpo` 时为 seq-mean-token-sum-norm | Dr.GRPO（verl `docs/algo/grpo.md`） |
| `actor.use_kl_loss` | True（系数 0.001） | 主实验不改；`ALGO=drgrpo` 时为 False | Dr.GRPO |
| `algorithm.norm_adv_by_std_in_grpo` | True | 主实验不改；`ALGO=drgrpo` 时为 False | Dr.GRPO；除以标准差会破坏无偏性 |
| `data.shuffle` / `data.seed` | False / 无 | True / 0, 1, 2 | 重复实验需要不同的数据顺序；同一 seed 下各方法的顺序相同 |
| `trainer.total_training_steps` | 无（total_epochs=15，约 1920 步） | **400** | 预算：约 3.1 个 epoch，每个 run 生成 3.2 万个回答 |
| `trainer.save_freq` | 20 | 100，只保留最新一个 checkpoint | 磁盘（每个 FSDP checkpoint 都含完整底模） |
| `trainer.rollout_data_dir` / `validation_data_dir` | 无 | run 目录 | 训练诊断 |
| `n_gpus_per_node` / `rollout.tensor_model_parallel_size` / micro batch | 2 / 2 / 40 | 按硬件设置 | 只影响硬件利用，不改变更新 |
| Qwen3-4B：`+data.apply_chat_template_kwargs.enable_thinking=False` | 无 | 仅在 Qwen3 时设置 | TinyZero 提示词自带 `<think>` |

沿用不变的关键值：每步 16 题 × n=5，`ppo_mini_batch_size=16`（一批数据恰好更新一次，严格 on-policy）；lr 3e-6；clip 0.2；温度 1、top_p 1、top_k −1；entropy 0；验证每 5 步一次，greedy，n=1。主实验（`ALGO=grpo`）还沿用：优势除以组内标准差、loss 按 token 平均、KL 系数 0.001（low_var_kl）。LoRA 下参考模型就是关闭 adapter 的同一个模型，不额外占显存，但每步多一次前向。

**使用 `ALGO=drgrpo` 时不要打开 `use_dynamic_bsz`。** v0.6.1 的 `seq-mean-token-sum-norm` 会按 micro batch 的大小缩放 loss，开启动态 batch 后每条序列的权重会随所在 micro batch 变化，从而破坏无偏性。官方脚本没有开启它。

## 4. 环境

推荐 2×A100/H100 80GB 或 2×L40S 48GB（官方脚本按 2 卡、TP=2 编写）。单张 80GB 卡可设 `NGPUS=1 TP=1`。RTX 5090 与下面镜像的兼容性尚未验证。

```bash
# 镜像（verl v0.6.1 文档推荐的 vLLM 镜像）
docker run --gpus all --shm-size=10g -it -v $PWD:/workspace verlai/verl:app-verl0.5-transformers4.55.4-vllm0.10.0-mcore0.13.0-te2.2 bash
cd /workspace && git clone https://github.com/kyle050316/countdown-coverage.git && cd countdown-coverage
python3 -m unittest -v test_verl_ext          # CPU 测试
bash scripts/setup_verl.sh --models           # verl v0.6.1 (d62da49) + 模型快照 + data_verl/ + 环境锁定文件
```

固定版本：verl `d62da4950573d7a4b7ef2362337952e7ab59e78d`；Qwen2.5-3B-Instruct `aa8e7253…`；Qwen3-4B `1cfa9a72…`（完整哈希见 `verl_ext/task.py`）。仓库路径中不能有空格（官方脚本不加引号地展开参数）。wandb 默认为 offline 模式，需要在线同步时设 `WANDB_MODE=online`。

## 5. 实验步骤

**阶段 1：初始模型探测**（val 集前 128 题 × 16 个样本）

```bash
SPLIT=val SAMPLES=16 bash scripts/eval_verl.sh initial
```

记录 q、格式率和 D₂…D₁₆。预先声明的规则：

- 不论 q 多低，都不做针对某个方法的处理；
- 如果 binary 训练到第 50 步时，rollout 的格式率仍低于 0.5，就停下讨论，并对所有方法统一处理。

**阶段 2：20 步试跑**（结果不用于结论）

```bash
TOTAL_STEPS=20 SAVE_FREQ=-1 RUN_SUFFIX=_profile bash scripts/train_verl.sh coverage 0
python3 -m verl_ext.rollout_stats runs_verl/qwen25_3b_grpo_coverage_s0_profile/rollouts --out /tmp/profile.csv
```

- 取 `train.log` 中 `timing_s/step` 第 6–20 步的中位数，乘以 400 即为单个 run 的耗时估计。
- 出现 OOM 时先调小 `MICRO`（例如 16），再考虑 `NGPUS` 和 `TP`。

**阶段 3：主实验**（Qwen2.5-3B-Instruct，4 个方法 × 3 个 seed × 400 步）

先跑 seed 0 的四个方法，以便尽早看到完整对比，再跑 seed 1 和 seed 2：

```bash
for seed in 0 1 2; do
  for m in binary coverage passk2 invfreq; do bash scripts/train_verl.sh $m $seed; done
done
```

每个 run 会生成 `runs_verl/<run>/`，其中包含：

- `launch.txt`：commit 和全部追加参数；
- `train.log`；
- `reward_log.jsonl`：每步的 q、碰撞率、Ĵ，以及"coverage 与 binary 打分不同"的组所占比例；
- `rollouts/`；
- `final_adapter/`。

**阶段 4：终点评估**（预先声明使用第 400 步；test 集 256 题 × 64 个样本，seed 1000，温度 1）

```bash
bash scripts/eval_verl.sh initial
for seed in 0 1 2; do for m in binary coverage passk2 invfreq; do bash scripts/eval_verl.sh qwen25_3b_grpo_${m}_s${seed}; done; done
for seed in 0 1 2; do
  python3 analyze.py compare --classes data/test_classes.jsonl --out eval_verl/compare_s${seed}.json \
    --files eval_verl/qwen25_3b_grpo_{binary,coverage,passk2,invfreq}_s${seed}_test_n64.jsonl
done
```

`analyze.py` 以第一个文件（binary）为参照，在以下子集中报告配对差值和 95% bootstrap CI：

- full；
- K≥2；
- 预先固定的分层：K=1（38 题）、K=2–7（101 题）、K≥8（117 题）；
- 各方法共同 C≥2 的子集（用于 κ）。

报告的指标：q、D₂、D₁₆、D₃₂、pass@16、pass@32、unique、cover16/32（即 D_N/min(K,N)）、found_frac（unique/K）、长度、无效率、截断率。

**阶段 5：可选扩展**（只有在主实验完成后才做，且事先声明）

- `ALGO=drgrpo` 下的 binary 与 coverage，检验无偏版本是否表现不同；
- Qwen3-4B 上做 binary 与 coverage 的对比，3 个 seed：
  ```bash
  MODEL=qwen3_4b bash scripts/train_verl.sh ...
  ```
- `ALPHA=0.5` 的 coverage 臂，用于画 Pareto 曲线；
- `ROLLOUT_N=8` 下的 binary 与 coverage，用于检验组大小的敏感性。

### 5.1 当前预实验：单张 A100、24 小时、seed 0

四个方法用同一个 seed、同一个步数，每训完一个就立刻评估，按 binary → coverage → passk2 → invfreq 的顺序跑。以下耗时都是猜测，以试跑实测为准：单步约 35–50 秒（官方 GRPO 带 KL，比 Dr.GRPO 多一次参考模型前向），每次 test 评估约 15–25 分钟。

| 阶段 | 内容 | 估计用时 |
|---|---|---|
| 0 | docker、`setup_verl.sh --models`、CPU 测试 | 0.5–1 h |
| 1 | 初始模型在 val 上探测 | ~5 min |
| 2 | 20 步试跑，测单步耗时 t 和显存 | ~20 min |
| 3 | 依次训练并评估 | 由 t 决定 |
| 4 | 初始模型 test 评估，`analyze.py compare` | ~25 min |

试跑之后、正式开跑之前定下步数和方法，写进笔记，之后补 seed 时照此执行：

- t ≤ 36 秒：4 个方法 × 400 步；
- 36 < t ≤ 48 秒：3 个方法 × 400 步（去掉 invfreq）；
- t > 48 秒：3 个方法 × 300 步。

单卡设置（只影响梯度累积次数，不改变更新本身）：

- 80GB：`NGPUS=1 TP=1 MICRO=16`；
- 40GB：`NGPUS=1 TP=1 MICRO=8`，并追加 `actor_rollout_ref.rollout.gpu_memory_utilization=0.5`；
- 可选：追加 `trainer.test_freq=20` 以减少验证次数，验证不影响训练。

```bash
SPLIT=val SAMPLES=16 bash scripts/eval_verl.sh initial
NGPUS=1 TP=1 MICRO=16 TOTAL_STEPS=20 SAVE_FREQ=-1 RUN_SUFFIX=_profile bash scripts/train_verl.sh coverage 0
for m in binary coverage passk2 invfreq; do
  NGPUS=1 TP=1 MICRO=16 TOTAL_STEPS=400 bash scripts/train_verl.sh $m 0 trainer.test_freq=20 \
    && bash scripts/eval_verl.sh qwen25_3b_grpo_${m}_s0
done
bash scripts/eval_verl.sh initial
```

只有一个 seed 时，结果只能算初步：`analyze.py` 的 CI 只反映题目抽样的随机性，而第 6 节的判定标准要求至少 2 个 seed。

## 6. 假设与判定标准（事先声明）

- **H1（主假设）**：coverage 相对 binary，D₁₆ 和 D₃₂ 都提高；q 下降不超过 0.01。要求三个 seed 的均值差大于 0，并且至少 2 个 seed 的配对 CI 下界大于 0。q 的 CI 下界需大于 −0.01。如果准确率条件不满足，就如实报告 Pareto 取舍，不宣称成功。
- **H2（区分解类是否有用）**：coverage 相对 passk2，D₁₆、cover16 更高，而 pass@16 相近。
- **H3（无偏推导是否有用）**：coverage 相对 invfreq，在 q 相当时 D₁₆ 更高，或在 D₁₆ 相当时 q 更高。官方 GRPO 下两者在只有两种分值的组里完全相同，H3 的结论要结合 `ALGO=drgrpo` 对照来看。
- **次要指标**：共同 C≥2 子集上 κ 更低。K=1 分层只用于检查准确率代价。

另外报告：

- 每个 seed 的结果，以及三个 seed 的均值和标准差（bootstrap CI 只反映题目抽样的随机性，不反映训练 seed 的随机性）；
- 训练曲线：q、Ĵ、每组不同解类数（来自 `rollout_stats`）、val 准确率（greedy，来自 verl 日志）；
- 实际生成的 token 数和耗时。

test 集只在终点使用一次，不得用来选温度、步数、α 或 seed。

## 7. 预算（估计，待第 2 阶段实测）

- 训练：每个 run 400 步 × 80 个回答。单步耗时乘以 400，再乘以 12 个 run。
- 评估：每次 1.6 万个回答，需另行测速；总共 13 次（初始模型 + 12 个 run）。
- 磁盘：每个 run 约保留 1 个 FSDP checkpoint（含底模，十几 GB），外加 adapter（约 0.2–0.5 GB）和 rollouts（几十 MB）。训练完成后可以删掉 `checkpoints/`，只保留 `final_adapter/`。

## 8. 已完成的验证（CPU，未运行 GPU）

- `python -m unittest test_verl_ext`：15 项全部通过。覆盖 TinyZero 的三档打分；四种 reward 的取值；batch 顺序被打乱后能否正确还原分组；验证集退化为准确率；组大小异常时报错；Dr.GRPO 下的穷举无偏性；invfreq 有偏；rollout 统计；adapter 前缀清理；按 K 归一化的指标。
- 用 verl v0.6.1 的真实代码做了接口检查（脚本没有提交，属于一次性检查）：
  - `RLHFDataset` 能读取 `data_verl`：Qwen2.5 的提示约 126 token，Qwen3 的 `enable_thinking=False` 模板生效；
  - `load_reward_manager` 加上 `BatchRewardManager` 能调用本 reward；
  - reward 写在每条回答的最后一个 token 上；
  - `compute_grpo_outcome_advantage(norm_adv_by_std_in_grpo=False)` 得到的正是 score 减组内均值。主实验所用的标准差归一化路径是 verl 默认代码，reward 部分与上述检查相同。
- **尚未验证**：GPU 训练、vLLM 能否加载 verl 保存的 LoRA（`eval_vllm.py` 会检查键名和 lora_alpha），以及吞吐和显存。

## 9. 已知限制

- 主实验用官方 GRPO，coverage 的梯度不是 D₂/2 的无偏估计（第 2 节）。如果要论证"无偏估计本身有效"，需要跑 `ALGO=drgrpo` 对照。
- vLLM 采样与 FSDP 重算 logprob 之间有数值差异，官方默认不做修正（`rollout_correction` 关闭）。因此无偏性只是近似成立。
- v0.6.1 的 vLLM 采样 seed 固定为 0，无法通过配置修改。不同 seed 之间的差异来自数据顺序（`data.seed`）和非确定性的计算核。
- 提示词去掉了 TinyZero 的 assistant 预填；验证器比 TinyZero 更严格（第 1 节）。
- 解类按现有规范化定义（只合并 +、× 的交换律和结合律）。结论只在这个定义下成立。

## 10. 与旧结果的关系

分支 `experiments/2026-11-08-coverage-grpo` 上的 0.5B 结果（各 3 个 seed）：

- test 上 q 只有 3–4%；
- 训练后 binary 的 D₃₂ 约为 0.047，coverage 约为 0.143，但 seed 间标准差约 0.10；
- 两者都低于 warm start 初始模型的 0.279。

也就是说，在模型几乎不会做这个任务时，RL 主要在压缩多样性。这正是 v2 换用 3B 模型并取消单解 SFT 的原因。旧代码（`train.py` 等）仍然保留，作为 0.5B 的对照。
