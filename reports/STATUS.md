# 当前状态

- 已确认：BERT-base 编码器 FFN、个人 GPU、PyTorch Profiler。
- 已完成：原课程 CPU 基线两轮 400 条样本、汇总脚本及第一周报告。
- 已验证：本机 4070 Laptop 的预训练 BERT-base CUDA 执行、FP32/FP16 各 1200 条采样、真实 CUDA profiler trace 与逐层 FFN 范围。
- 已复测：FP32 最大输入出现 50 条跨计时器异常；独立进程 100 条复测未复现，原因尚未确定。原始数据保留，异常组不用于收益结论。
- 已验证：家中 RTX 3090 Windows 独立环境，预训练 BERT smoke、FP32/FP16 各 1200 条采样及 i9-13900KF 原课程 CPU 两轮 400 条；完整采样、汇总复算、重复误差检查通过，未检出跨时钟异常。
- 已通过：共 21 项统计、采样完整性、kernel 摘要、trace 验收与异步 FFN 归属单元测试。
- 已完成：用户手动重启后安装 Ubuntu 26.04.1，建立独立 Python 3.12 / torch 2.7.1+cu126 / Transformers 4.57.6 环境；3090 Linux FP32/FP16 各1200条采样通过，未检出跨时钟异常。
- 已验证：3090 的真实 CUDA profiler，单层FFN/encoder trace分别含15/639个kernel事件；12层FFN各3次调用，经CPU启动关联归属，占该小配置kernel时长之和40.3%。Windows原失败记录保留。
- 未完成：自定义 CUDA 算子、优化收益、完整模型替换与误差验证。
- 未执行：任何 NCCL 跨卡性能测试。

报告入口：`week01-cpu-8945hs-wsl/REPORT.md`、`4070-local-validation/REPORT.md`、`home-3090-windows-20261201/REPORT.md`、`home-3090-wsl-20261201/REPORT.md`。Windows与Linux结果分开记录；Linux核心依赖对齐4070，但当前未作跨硬件性能比结论。下一步验证真实模型中的融合候选与输出误差。
