# 12 月 1 日提交材料

先看 [实验日报](REPORT.md)，或下载 [PDF](daily-report.pdf)。报告分为最初的 CPU 基础任务、后续 BERT GPU 实验和明日安排。

| 内容 | 代码、数据和说明 | 独立附件 |
|---|---|---|
| CPU 基础任务：Bias + ReLU 分步基线、正确性、两轮计时与汇总 | [CPU 入口](CPU.md)，直接链接 C++、驱动、两轮 CSV 和汇总表 | [CPU 代码与数据](cpu-code-and-data.zip) |
| BERT-base FFN：RTX 3090 基线、延迟波动复查、PyTorch Profiler | [GPU 入口](GPU.md)，直接链接测量、分析脚本和实验记录 | [GPU 代码与数据](code-and-data.zip) |

CPU 包只含相关教学代码、统计脚本、400 条原始采样和复现说明。GPU 包包含相关脚本、9,000 条采样及分析摘要。两包均不含整个仓库、模型权重或大型 trace。

本次整理没有新增测量。CPU 代码由导师提供，已完成的是复现与统计；GPU 自定义融合算子还未实现，后续计划与已有结果在报告中分开说明。
