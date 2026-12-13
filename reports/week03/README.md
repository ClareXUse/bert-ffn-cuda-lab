# 第三周报告（审阅稿）

2026 年 12 月 12 日整理。沿用前两周版式，第一页为导师任务，第二页为自行补充的验证、分析与后续安排。尚未向导师发送。

- [两页报告 PDF](../../output/pdf/week03-report.pdf)
- [LaTeX 源文件](../../output/pdf/week03-report.tex)
- [实现代码](../../coursework/week03/)
- [完整结果与分析文字](local-validation-20261212/README.md)
- [12 行精度 CSV](local-validation-20261212/precision.csv)
- [四张改写图](local-validation-20261212/rewritten-graphs.json)与[逐图审计](local-validation-20261212/graph-audit.json)
- [运行来源与输入、源码摘要](local-validation-20261212/metadata.json)
- [测试日志](local-validation-20261212/tests.log)与[独立计算路径复算](local-validation-20261212/independent-recalculation.json)
- [复现命令](local-validation-20261212/REPRODUCE.md)
- [精简交付清单](LINKS.md)

本批是当前客户端的 CPU 实验，已实际完成实现、运行与不同计算路径自检，尚待另一执行者独立复现。没有新增 GPU 性能样本，没有把图 Pass 写成 PyTorch 编译器 Pass，也没有把软件 FP8 编解码写成硬件加速。诊断模型训练及 Runtime 扩展不在本次完成项内。

主要结果：四图十二组全部可见输出对照通过，融合数为 1/0/0/0，重复改写均为 0；四形状三路径共 12 行结果。单独 FP8 最大绝对误差为 0.0625，置零及组合路径为 0.21875。本批输入的两类误差位置分开，组合路径 RMSE 更大；输出零值率只略有增加，不能由此推断性能收益。

报告表格由 `build_report.py` 读取真实 CSV 生成。生成 PDF 需要 XeLaTeX 与 Windows 中文字体，不影响标准库实验复现。两页已分别渲染检查。输入文件与运行源码摘要同固定源码提交逐项核对一致。发布文件摘要见 `artifact-manifest.json`；不改历史实验记录。
