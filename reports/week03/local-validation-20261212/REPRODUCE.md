# 最小复现

从固定发布提交检出，Python 3.9+ 标准库即可，不需要PyTorch、CUDA或模型。以下在仓库根执行，`<new-output>` 为新建的输出目录；不要覆盖原始结果。

```text
python coursework/week03/graph_pass.py coursework/输入/图样例.json <new-output>/rewritten-graphs.json --audit <new-output>/graph-audit.json
python coursework/工具/lab.py graph <new-output>/rewritten-graphs.json
python coursework/week03/precision.py --shapes coursework/输入/形状.csv --out <new-output>
python -m unittest discover -s coursework/week03 -p test_week03.py -v
python coursework/week03/verify_results.py <new-output>
```

先创建输出目录。原始图、边界、形状和lab.py未改动，输入与源码哈希见metadata.json。graph-audit记录首轮/第二轮改写数；precision.csv恰好12行；error-diagnostics.json记录幅值分区；independent-recalculation.json是不同计算路径的复算回执。

本批代码运行于当前客户端，源码提交见metadata，不声称开发端执行或独立评审已完成。完整报告是本地准备的审阅稿，发送导师的操作另记。
