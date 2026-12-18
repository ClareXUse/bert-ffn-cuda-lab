# 实验进度

2026-12-18 第四周更新：CPU共享库与token分片基础交付完成开发自检；已将拼接、正确性检查、哈希和测量文件写入移到全部采样之后，新增预热及各进程加载回执。干净检出实测240个正式请求、60个预热请求通过，66项WSL测试通过。当前四形状均未观察到双进程端到端收益。详见[第四周验收入口](week04/ACCEPTANCE.md)和[修正记录](week04/PROTOCOL_REVIEW.md)。独立评审与GPU迁移仍未完成；下文保留早期阶段的历史状态。

2026-12-02 更新：导师评审后确认第二轮两路径的预热历史不一致，采样间还穿插输出检查与文件写入。优先按[修正方案](protocol-review-20261202/REVIEW.md)复测关键配置；当前尚无修正后的实测结果。原始数据保留，原 Graph 对照不用于量化因果收益。

截至 2026-12-01，已完成原课程第一周 CPU 基线，以及 BERT-base 在 RTX 4070 Laptop 和 RTX 3090 上的推理基线与 profiling。自定义 CUDA 算子、模型替换后的误差检查和优化收益仍待完成。

| 实验 | 当前结果 | 报告 |
|---|---|---|
| AMD 8945HS CPU | 两轮共 400 条采样，完成汇总 | [第一周 CPU 基线](week01-cpu-8945hs-wsl/REPORT.md) |
| RTX 4070 Laptop / WSL2 | FP32、FP16 各 1200 条采样，CUDA trace 可用 | [4070 流程验证](4070-local-validation/REPORT.md) |
| RTX 3090 / Windows | FP32、FP16 各 1200 条，另有 i9-13900KF CPU 400 条；原生 profiler 缺少 CUDA 事件 | [Windows 基线](home-3090-windows-20261201/REPORT.md) |
| RTX 3090 / WSL2 | FP32、FP16 各 1200 条，CUDA trace 与逐层 FFN 分析完成 | [WSL 实验与分析](home-3090-wsl-20261201/REPORT.md) |

3090 在 B=1、S=128、FP32 下，FFN 占编码器 kernel 累计时间约 40.3%；独立单层 FFN 中 GEMM 约占 90.7%。这些占比只描述该配置的 kernel 时间构成。下一步保留原生 Linear，验证融合候选在算子、FFN 和编码器上的输出误差与性能。

4070 的 FP32 最大输入有 50 条跨计时器异常，独立进程复测 100 条未再出现，原因尚未确定；原异常组保留，不用于优化收益结论。3090 的 Windows、Linux 完整基线均未检出此类异常。Linux 核心依赖与 4070 对齐，系统条件分别记录，目前未计算跨硬件性能比。

第一轮的 21 项测试覆盖统计、采样完整性、kernel 摘要、trace 检查和异步 FFN 归属。两种精度的重复前向检查均通过，第一轮尚未检查跨精度误差；第二轮已补充五组对照，候选算子仍待实现和验收。NCCL 跨卡测试尚未执行。

第二轮已整理[观察与验证方案](round02/PLAN.md)，并在 RTX 4070 Laptop 上完成[1800 条流程验证](round02/4070-validation/REPORT.md)。检测到背景 GPU 活动，结果不作优化收益结论；运行入口已增加负载检查。RTX 3090 的[第二轮正式复测](round02/3090-validation/REPORT.md)已完成 55 个子进程、9000 条采样、5 组跨精度对照和 5 份 CUDA trace，覆盖与统计复算通过。小 FFN 的进程间 P50 较稳定，大 FFN 长尾仍存在；延长预热没有普遍消除波动。FP16 编码器 replay 的 Event 区间较短，只作为提交路径诊断。逐层分析已支持 CUDA Runtime/Driver 启动事件，Windows 与 Linux 均为 29 项测试通过；尚无自定义算子收益。
