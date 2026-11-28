# Countdown Coverage

“Learning to Cover Multiple Correct Solutions”的小规模复现实验：比较正确性奖励与正确解覆盖率优势。

## 主线 v2：verl v0.6.1 官方 LoRA GRPO（Qwen2.5-3B-Instruct）

**状态：代码和 CPU 测试完成，尚未在 GPU 上运行。** 完整方案、公式、配置偏离清单和判定标准见 [EXPERIMENT_PLAN_V2.md](EXPERIMENT_PLAN_V2.md)。

- 训练直接调用 verl 官方脚本 `examples/grpo_trainer/run_qwen2_5-3b_gsm8k_grpo_lora.sh`（不修改），只在末尾追加数据、reward 函数、seed 和预算。主实验沿用官方 GRPO 设置（`ALGO=grpo`，默认）；`ALGO=drgrpo` 会改用 verl 文档中的 Dr.GRPO 三个开关，此时 coverage 的梯度是无偏的。
- 四组共用一套配置：
  - 基线：`binary`（GRPO，正确为 1、错误为 0）、`entropy`（同样的 reward，加 `entropy_coeff=0.001`）；
  - 我们的方法：`coverage`（poster 中的 Frequency-based reward）、`adaptive`（poster 中的 Adaptive balance reward，λ 由 binary 校准的 q_min 调节，见 `verl_ext/calibrate_qmin.py`）；
  - `passk2`、`invfreq` 保留为可选消融。
- `verl_ext/`：
  - `countdown_reward.py`：组内 reward，供 `reward_manager=batch` 使用；
  - `task.py`：TinyZero 提示词和判分；
  - `make_parquet.py`：把数据转成 verl 格式；
  - `eval_vllm.py`：test 集上 64 个样本的覆盖率评估；
  - `rollout_stats.py`：训练过程诊断；
  - `calibrate_qmin.py`：根据 binary run 计算 adaptive 的准确率目标。
- `scripts/`：`setup_verl.sh`（固定 verl 和模型版本）、`train_verl.sh <method> <seed>`、`eval_verl.sh <run>`；Colab 上用 `setup_colab.sh` 安装、用 `colab_pipeline.sh` 一键运行（Drive 上断点续训，W&B 监控，见方案 5.2）。
- 测试：`python -m unittest -v test_verl_ext`（CPU，包含 Dr.GRPO 下的穷举无偏性检验）。

```bash
bash scripts/setup_verl.sh --models
bash scripts/train_verl.sh coverage 0
bash scripts/eval_verl.sh qwen25_3b_grpo_coverage_s0
```

以下是 v1 的 0.5B 单卡流程，保留作对照，不再是主线。

## 内容（v1）

- `core.py`：安全表达式验证、解类规范化、修正优势、覆盖率指标。
- `train.py`：Qwen2.5-0.5B-Instruct + LoRA，支持 warm/train/eval。
- `data/`：固定的 2048 train / 128 val / 256 test，以及训练集内的 256 条 warm 示例。
- `prepare.py` / `audit_data.py`：按固定上游版本重建与审计数据。
- `analyze.py`：配对 bootstrap 比较。
- [完整实验说明](EXPERIMENT_GUIDE.txt)：公式、三组实验、最终评估、限制及排错。
- [已有测试记录](validation.txt)；[数据来源](DATA_PROVENANCE.md)。

## 云端安装（RTX 5090）

在有兼容驱动的 Linux GPU 机器上，使用 Python 3.11 或 3.12：

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python -m unittest -v test_core
python -m pip freeze > environment-lock.txt
```

CPU 测试可在无 GPU 的机器上执行，只需安装该平台对应的 PyTorch。完整训练需要 CUDA 和 BF16。

## 首轮运行

先测初始单样本正确率：

```bash
python train.py eval --out eval/probe_base.jsonl --split val --limit 64 --samples 16
```

若 q < 0.01，按完整说明完成共同 warm start，并为后续命令添加 `--init warm/final`；所有方法必须使用同一起点。

```bash
python train.py train --method coverage --steps 20 --val-every 0 --out runs/profile_s0
```

短试跑通过后，丢弃 profile 模型，正式从共同起点训练：

```bash
python train.py train --method binary --steps 300 --seed 0 --out runs/binary_s0
python train.py train --method matched --steps 300 --seed 0 --out runs/matched_s0
python train.py train --method coverage --steps 300 --seed 0 --out runs/coverage_s0
```

输出目录必须是新目录，防止混淆运行。显存不足先将 `--micro 2` 改为 `--micro 1`。评估、统计命令见完整说明。

## 合作约定

1. 队员各自 clone，并在各自分支修改代码，合并前复查差异。
2. 一次正式运行记录 Git commit、配置、数据 manifest、依赖版本及输出目录。
3. 共享一张 GPU 时正式任务依次运行；各自云端代码目录分开，避免覆盖。
4. 固定数据划分和解类定义；不要用测试集挑选参数。
5. 模型、训练日志和密钥不提交 Git。需要分享结果时使用约定的结果存储位置。
6. GitHub 仓库权限与 Vast SSH 权限分别管理；取得仓库权限不会自动获得 GPU 登录权限。

模型权重在首次执行时从 Hugging Face 下载；仓库不包含权重，也不包含原始 proposal PDF。

## 离线模型加载与后台日志

在无法直接访问 Hugging Face 的实例上，先下载固定 revision 的快照并验证文件，再给所有 train/eval/warm 命令添加：

```bash
--model-path /workspace/.hf_home/hub/models--Qwen--Qwen2.5-0.5B-Instruct/snapshots/7ae557604adf67be50417f59c2c2f167def9a775
```

只设置 HF_HUB_OFFLINE 仍可能触发 Transformers 4.57.3 的 tokenizer 元信息查询；显式本地目录避免该调用。
本参数不改变模型、数据或训练算法。代码按原固定 revision 记录来源，传入前应核对本地文件确为该快照。

在本项目的 Vast 部署目录 `/workspace/countdown-coverage` 中，`run_logged.sh` 已设置离线模型路径和日志：

```bash
bash run_logged.sh probe_01 eval --out eval/probe_01.jsonl --split val --limit 64 --samples 16
# 长任务在 tmux 中启动；新实验使用新标签和输出目录。
tmux new-session -d -s countdown-profile 'bash /workspace/countdown-coverage/run_logged.sh profile_01 train --steps 20 --val-every 0 --out runs/profile_01'
```

日志保存在 logs/<标签>.log，退出码保存在 logs/<标签>.exit。
共享 GPU 文件锁只约束通过此入口启动的实验；不要绕过入口同时启动其他 GPU 任务。
