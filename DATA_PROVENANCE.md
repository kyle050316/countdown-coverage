# 数据来源

数据由 https://huggingface.co/datasets/gaijingchu/countdown-4-10-50 派生。
固定 revision：`6803d9f440935a27cc707e72422115feb8489efb`。
上游 dataset card 标注 MIT；数据遵循上游许可。此声明不为本仓库原创代码另行授予开源许可。

这里只保留任务的数字和目标，按 `(sorted(nums), target)` 去重后以 seed=2026 重新划分。
原始测试题与原始训练题重叠，因此没有沿用上游 split。
`warm.jsonl` 是从训练题生成并验证的单解示例；`test_classes.jsonl` 是固定语法下枚举的测试题解类。
逐文件哈希及样本数见 `data/manifest.json`，审计记录见 `data_audit.json`。
重建命令：`python prepare.py --out data_rebuilt`，对照 manifest 验证。

扩展数据来源：https://huggingface.co/datasets/Jiayi-Pan/Countdown-Tasks-3to4
其记录见审计文件；本仓库没有包含该来源的完整原始数据。
