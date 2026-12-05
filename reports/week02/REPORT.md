# 第二周实验报告

2026-12-05 按第一份报告的 LaTeX 版式重新整理，实验仍采用 12 月 4 日已验收的数据，没有新增性能测量。

导师阅读版本：[两页 PDF](../../output/pdf/week02-report.pdf)，[LaTeX 源码](../../output/pdf/week02-report.tex)。第一页写导师基础实现、索引验证、CPU 对照和中间张量；第二页写 RTX 3090 的真实 CUDA 验证、设备与 host 时间、结果限制和后续安排。表格从已核验 CSV 自动生成。

任务书要求的一页实现说明仍保留为[单页附件](../../output/pdf/week02-implementation.pdf)。首次记录、失败、原始 CSV 与后续复核均保持原样；完整证据见[验收入口](ACCEPTANCE.md)及[复核附录](audit/README.md)。CPU decode 与 GPU decode host 均不宣称稳定收益。

12 月 4 日的[独立验收回报](https://github.com/ClareXUse/bert-ffn-cuda-lab/pull/70#issuecomment-7413466085)对应源提交 `97b8432c89e773f8cf440ee716ec6269d08288bd`。本次仅整理呈现，不将旧版本的验收自动算作新测量或导师本人确认。

重建需要 XeLaTeX 和第一份报告使用的 Windows 中文字体：

```text
python coursework/week02/render_week02_latex.py
```

该命令读取 CPU 与 GPU 单次协议的 comparison.csv，生成三个表格，并编译两次。不会执行 benchmark、改写原始数据或汇总表。正文模板在 `report-template.tex`；单页附件的旧生成入口不变。
