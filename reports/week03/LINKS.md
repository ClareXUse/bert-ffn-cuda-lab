# 第三周代码与数据入口

本页用于审阅，只列本周相关材料，不要求下载整个仓库。结果固定在提交 `1573985e55fee085dd2bcf790e2b899abc35c0cc`；PDF 及 LaTeX 另随报告提供。

|材料|固定链接|
|---|---|
|全部本周实现（6 个 Python 文件）|[coursework/week03](https://github.com/ClareXUse/bert-ffn-cuda-lab/tree/1573985e55fee085dd2bcf790e2b899abc35c0cc/coursework/week03)|
|结果说明、日志及复现命令|[本批结果目录](https://github.com/ClareXUse/bert-ffn-cuda-lab/tree/1573985e55fee085dd2bcf790e2b899abc35c0cc/reports/week03/graph-index-validation-20261213)|
|12 行精度原始数据|[precision.csv](https://github.com/ClareXUse/bert-ffn-cuda-lab/blob/1573985e55fee085dd2bcf790e2b899abc35c0cc/reports/week03/graph-index-validation-20261213/precision.csv)|
|四张改写图|[rewritten-graphs.json](https://github.com/ClareXUse/bert-ffn-cuda-lab/blob/1573985e55fee085dd2bcf790e2b899abc35c0cc/reports/week03/graph-index-validation-20261213/rewritten-graphs.json)|
|逐图融合与幂等记录|[graph-audit.json](https://github.com/ClareXUse/bert-ffn-cuda-lab/blob/1573985e55fee085dd2bcf790e2b899abc35c0cc/reports/week03/graph-index-validation-20261213/graph-audit.json)|
|分区误差原始统计|[error-diagnostics.json](https://github.com/ClareXUse/bert-ffn-cuda-lab/blob/1573985e55fee085dd2bcf790e2b899abc35c0cc/reports/week03/graph-index-validation-20261213/error-diagnostics.json)|
|实际运行来源、输入及代码 SHA256|[metadata.json](https://github.com/ClareXUse/bert-ffn-cuda-lab/blob/1573985e55fee085dd2bcf790e2b899abc35c0cc/reports/week03/graph-index-validation-20261213/metadata.json)|
|另一计算路径逐行复算|[independent-recalculation.json](https://github.com/ClareXUse/bert-ffn-cuda-lab/blob/1573985e55fee085dd2bcf790e2b899abc35c0cc/reports/week03/graph-index-validation-20261213/independent-recalculation.json)|

修订增加 [Pass 原始耗时](https://github.com/ClareXUse/bert-ffn-cuda-lab/blob/1573985e55fee085dd2bcf790e2b899abc35c0cc/reports/week03/graph-index-validation-20261213/pass-timing.csv)、[规模统计与访问计数](https://github.com/ClareXUse/bert-ffn-cuda-lab/blob/1573985e55fee085dd2bcf790e2b899abc35c0cc/reports/week03/graph-index-validation-20261213/pass-scaling.json)及[旧版缺陷回放](https://github.com/ClareXUse/bert-ffn-cuda-lab/blob/1573985e55fee085dd2bcf790e2b899abc35c0cc/reports/week03/graph-index-validation-20261213/legacy-regression-failures.log)。

这里的“独立计算路径”是指不调用被测实现的复算脚本，不代表另一人员已经完成验收。实验均为标准库 CPU 运行。
