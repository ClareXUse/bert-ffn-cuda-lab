# 当前状态

- 已确认：BERT-base 编码器 FFN、个人 GPU、PyTorch Profiler。
- 已完成：原课程 CPU 基线两轮 400 条样本、汇总脚本及第一周报告。
- 已验证：本机 4070 Laptop 的预训练 BERT-base CUDA 执行、FP32/FP16 各 1200 条采样、真实 CUDA profiler trace 与逐层 FFN 范围。
- 已复测：FP32 最大输入出现 50 条跨计时器异常；独立进程 100 条复测未复现，原因尚未确定。原始数据保留，异常组不用于收益结论。
- 已通过：7 项统计、采样完整性、kernel 摘要等单元测试。
- 未验证：家中 RTX 3090 环境和测量；等待家中助手接入协作 Issue。
- 未完成：自定义 CUDA 算子、优化收益、完整模型替换与误差验证。
- 未执行：任何 NCCL 跨卡性能测试。

报告入口：`week01-cpu-8945hs-wsl/REPORT.md`、`4070-local-validation/REPORT.md`。本机数据不能代替 3090 验收，后续结论以目标设备实测和 Git commit 为依据。
