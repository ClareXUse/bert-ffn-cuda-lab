# 第二周导师任务验收入口

先读按第一份报告版式整理的[两页实验报告 PDF](../../output/pdf/week02-report.pdf)，其[说明与源码入口](REPORT.md)单独列出。任务书要求的[单页实现说明 PDF](../../output/pdf/week02-implementation.pdf)和同内容的 [Markdown](IMPLEMENTATION.md)继续作为附件。核心结果是：Bias + ReLU 实现和所测输入正确性通过；较大形状的本轮 CPU 收益保留，decode 稳定收益未建立。GPU 是独立补充验证，不能代替导师 CPU 基础交付。

下面按[原始任务书](../../coursework/briefs/第02周任务书.pdf)逐项对应已有证据。表中“已自检”保留开发端当时状态；12 月 4 日[独立验收](https://github.com/ClareXUse/bert-ffn-cuda-lab/pull/70#issuecomment-7413466085)已通过基础交付及 GPU 补充证据复核，未重复运行 RTX 3090。导师本人确认另记。

|原要求|交付与可核验证据|自检结果与边界|
|---|---|---|
|共享逐元素函数、边界判断、偏置广播和激活|[element.cuh](../../coursework/工具/element.cuh)、[candidate.hpp](../../coursework/工具/candidate.hpp)|`i % hidden` 广播；有限 FP32 输入通过，NaN/Inf 和输入输出别名不在覆盖内|
|CUDA 一维全局索引，相邻线程连续访问|[kernel.cu](../../coursework/工具/kernel.cu)、[真实 GPU 测试](audit/gpu-correctness.log)|128 线程/块；额外发射一块并检查前后哨兵|
|先保留首次真实失败，再通过五组索引/哨兵测试|[起点失败](initial/index-test.log)、[原五组测试](../../coursework/工具/index_test.cpp)、[全新检出通过日志](review/fresh-checkout/index-test.log)|起点 `n=1,i=0`、退出码 1；空入口未写输出，修复后五组通过|
|四形状误差 ≤1e-6|[原 CPU 两份 CSV](cpu/)、[补测明细](audit/cpu/samples.csv)|当前四形状观测最大误差 0；真实 GPU 另有 114 组输入、228 份输出核对|
|同设备、同编译器与参数、第一周统计口径|[CPU 构建回执](audit/cpu/build-receipt.json)、[原汇总脚本](../../scripts/summarize_coursework.py)、[对照表](cpu/comparison.csv)|原交付预热 10/采样 50、先 base 后 candidate；另做十对进程、AB/BA 平衡的重复实验|
|报告 P50/P95、实际加速比并解释形状差异|[一页说明](IMPLEMENTATION.md)、[补测对照](audit/cpu/comparison.csv)、[敏感性分析](review/README.md)|decode P50 中位数同为 0.9 μs；其他三形状 P50 比值 1.110–1.139×；没有设定必须正收益|
|核算中间张量空间与逻辑访问量|[首次报告中的内存表](README.md)、[当前缓冲生命周期说明](../../coursework/week02/README.md)|tmp 为 `4N` 字节，减少逻辑访问 `8N`；未声称测得进程实际峰值或 DRAM 流量|
|源码、两份原始 CSV、对照表、一页说明|[源码目录](../../coursework/工具/)、[base.csv](cpu/base.csv)、[candidate.csv](cpu/candidate.csv)、[对照表](cpu/comparison.csv)、[PDF](../../output/pdf/week02-implementation.pdf)|基础交付齐备；首次记录、后续复核和 GPU 附录分别保存|

GPU 补充验收入口：[复核报告](audit/README.md)、[memcheck](audit/memcheck.log)、[initcheck](audit/initcheck.log)、[单次 Event/host 对照](audit/gpu-isolated/comparison.csv)、[独立 profiler](audit/profiler/)。GPU decode host 区间跨 1，不能宣称稳定收益；批量摊销单独列出。

在仓库根目录执行下面一条命令即可离线检查交付。只需要 Git 和 Python 3.10+ 标准库，不需要 GPU、模型或原执行机器的二进制。

```text
python coursework/week02/verify_delivery.py --git-ref HEAD
```

此命令核对 Git/工作区字节和完整清单、880 个归档原文件、合并 CSV，并从原始 CSV 重算每进程 P50/P95 和配对区间，逐单元格检查已提交的结果表，最后核对实现说明中的 CPU 数字和三位小数加速比。它不会改写结果表。编译及实际重跑按[复现说明](audit/REPRODUCE.md)进行，使用新的输出目录；校验通过不等同于在另一台机器重新获得相同耗时，也不等同于独立评审通过。
