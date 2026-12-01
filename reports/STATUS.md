# 实验进度

截至 2026-12-01，已完成原课程第一周 CPU 基线，以及 BERT-base 在 RTX 4070 Laptop 和 RTX 3090 上的推理基线与 profiling。自定义 CUDA 算子、模型替换后的误差检查和优化收益仍待完成。

| 实验 | 当前结果 | 报告 |
|---|---|---|
| AMD 8945HS CPU | 两轮共 400 条采样，完成汇总 | [第一周 CPU 基线](week01-cpu-8945hs-wsl/REPORT.md) |
| RTX 4070 Laptop / WSL2 | FP32、FP16 各 1200 条采样，CUDA trace 可用 | [4070 流程验证](4070-local-validation/REPORT.md) |
| RTX 3090 / Windows | FP32、FP16 各 1200 条，另有 i9-13900KF CPU 400 条；原生 profiler 缺少 CUDA 事件 | [Windows 基线](home-3090-windows-20261201/REPORT.md) |
| RTX 3090 / WSL2 | FP32、FP16 各 1200 条，CUDA trace 与逐层 FFN 分析完成 | [WSL 实验与分析](home-3090-wsl-20261201/REPORT.md) |

3090 在 B=1、S=128、FP32 下，FFN 占编码器 kernel 累计时间约 40.3%；独立单层 FFN 中 GEMM 约占 90.7%。这些占比只描述该配置的 kernel 时间构成。下一步保留原生 Linear，验证融合候选在算子、FFN 和编码器上的输出误差与性能。

4070 的 FP32 最大输入有 50 条跨计时器异常，独立进程复测 100 条未再出现，原因尚未确定；原异常组保留，不用于优化收益结论。3090 的 Windows、Linux 完整基线均未检出此类异常。Linux 核心依赖与 4070 对齐，系统条件分别记录，目前未计算跨硬件性能比。

当前 21 项测试覆盖统计、采样完整性、kernel 摘要、trace 检查和异步 FFN 归属。两种精度的重复前向检查均通过，但候选算子及跨精度误差需要另测。NCCL 跨卡测试尚未执行。

第二轮已整理[观察与验证方案](round02/PLAN.md)，并在 RTX 4070 Laptop 上完成[1800 条流程验证](round02/4070-validation/REPORT.md)。检测到背景 GPU 活动，结果不作优化收益结论；运行入口已增加负载检查。当前 27 项测试通过，RTX 3090 第二轮结果尚待执行端回报。
