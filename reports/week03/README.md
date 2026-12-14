# 第三周报告：修订稿

2026 年 12 月 13 日按本轮代码审查反馈修订。保持前两周版式：第一页为导师任务及 12 行精度表，第二页为本次修正、补充回归和 CPU Pass 耗时。尚未取得本轮导师复审或另一执行者独立验收。

- [两页报告 PDF](../../output/pdf/week03-report.pdf)与[LaTeX](../../output/pdf/week03-report.tex)
- [当前实现](../../coursework/week03/)与[固定版本代码、数据链接](LINKS.md)
- [本轮说明、原始耗时、计数与全部日志](graph-index-validation-20261213/README.md)
- [15 项测试](graph-index-validation-20261213/tests.log)、[旧版缺陷回放](graph-index-validation-20261213/legacy-regression-failures.log)与[回归对照](graph-index-validation-20261213/regression-check.json)
- [12 行精度结果](graph-index-validation-20261213/precision.csv)与[另一计算路径复算](graph-index-validation-20261213/independent-recalculation.json)
- [实际运行源码、命令和摘要](graph-index-validation-20261213/metadata.json)
- [复现脚本](run_revision_validation.py)：必须用 `--out` 指定不存在的新目录，不覆盖归档结果。
- [初版结果](local-validation-20261212/README.md)与[初版 PDF](../../output/pdf/archive/week03-report-20261212.pdf)保持不变。

本次改为一次建立消费者索引和图输出集合，保留重复输入的边计数；从深拷贝副本重建节点，避免未融合节点共享对象。另去掉精度复算脚本的逐行线性查找。两个方向的修改隔离与遍历次数上限回归可暴露旧版缺陷；修订版 15 项测试、64 张混合图新旧结构对照和 192 组输出对照通过。原四图、审计、幂等与 12 行精度数值均未改变。

CPU Pass 对照使用 5 个独立子进程，共 180 条原始记录。4,096 节点的可融合图，五进程中位耗时从 624.1304 ms 降为 12.9890 ms；原输入节点访问从 8,409,088 次减为 16,384 次。背景负载未隔离，结果只适用于本次合成图，不是模型或 GPU 运行时收益。运行口径及各进程统计见结果目录。

没有新增 GPU 测量、模型训练或原生 FP8 加速结果。原本的数值检查不能证明复杂度或引用隔离，这是本次新增检查的原因。发布文件大小与 SHA256 见 `artifact-manifest.json`，原始结果不回填。
