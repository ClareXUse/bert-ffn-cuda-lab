# 交付可核验性与敏感性复查

本轮没有追加性能采样，也没有改动被测 Bias + ReLU 算子。工作集中在导师验收入口、只读复算、元数据约束和全新检出验证；原始测量及此前统计表保留。

原总核验命令只验证文件哈希和原始归档一致性。现在还会按原始 CSV 重算三套实验的每进程 P50/P95、配对几何均值及 bootstrap 区间，逐单元格检查提交的结果表，失败时不会把旧表覆盖成新表。浮点比对容差为相对/绝对 `1e-12`，只容纳 Python 版本间末位舍入差异。原始测量字节仍要求 SHA256 完全相同。

实现说明的 CPU 表也纳入核验：P50/P95 必须与复算表相同，比值按三位小数舍入。如果说明页仍保留旧 decode 的 1.125×，即使其他数据未改，也会被拒绝。PDF 从这份 Markdown 生成，减少人工维护两份数字的风险。

另补了协议约束：CPU 必须预热 10、采样 50、batch=1；GPU 审计协议必须预热 100、采样 200、batch=1 或 64；重复数必须为正偶数，记录的随机种子必须重现执行顺序。这样可以发现将 CPU 元数据误标成 batch64 后错误缩小耗时等问题。新增测试覆盖伪造的预热/批大小、空设计以及被改写的统计单元格。

基于原有十对进程数据，再按 AB（base 先执行）和 BA（candidate 先执行）分组，并依次去掉一对重算几何均值。此为事后敏感性分析，不是新实验或新的置信区间；每个次序只有五对，不能据此估计因果次序效应。完整结果见 [sensitivity.csv](sensitivity.csv)，可用 `python coursework/week02/review_sensitivity.py` 重算。

|条件|AB 比值几何均值|BA 比值几何均值|逐次去掉一对后的范围|
|---|---:|---:|---:|
|CPU decode|1.0000|1.0482|1.0132–1.0265|
|CPU prefill|1.1209|1.1223|1.1210–1.1219|
|CPU long|1.1374|1.1373|1.1369–1.1380|
|CPU tail|1.1118|1.1084|1.1092–1.1111|
|GPU 单次 decode host|1.0920|1.0475|1.0530–1.1033|
|GPU 单次 prefill host|1.2307|1.2027|1.1633–1.2336|

CPU 三个较大形状在两种次序下都有收益，且去掉任一对后未改变方向。decode 的较弱结果对估计量和次序分组更敏感，保持“稳定收益未建立”的结论。GPU decode host 去掉一对后的点估计大于 1，不能推翻此前配对区间跨 1 的结果；两种诊断回答的问题不同。未以删掉慢进程后的结果替换原结论。

导师基础交付见[逐项验收表](../ACCEPTANCE.md)。[单页 PDF](../../../output/pdf/week02-implementation.pdf)由已有实现说明生成，嵌入中文字体并检查页数、关键文本和渲染；数据与 Markdown 使用同一来源。完整交付仍待独立评审验收。

已从提交 `f8513b9` 建立新的 detached worktree。该目录起初没有二进制或散落的编号原始文件，仅凭提交中的归档即可复算。重新编译导师原索引测试、补充语义测试和 CPU benchmark；五组导师测试与九组语义测试通过。新 CPU 构建回执中的全部源文件哈希与实测构建一致，没有重新追加性能采样。见[检出记录](fresh-checkout.json)、[构建日志](fresh-checkout/build.log)、[索引测试](fresh-checkout/index-test.log)、[语义测试](fresh-checkout/semantic-test.log)。这些检查仍由同一开发执行者完成，不称作独立评审。

随后在该检出目录用 `a37b6e1` 版核验工具分别运行 [Python 3.10.9](fresh-checkout/final-verification-python310.log) 和 [Python 3.12.16](fresh-checkout/final-verification-python312.log)，两者均通过全部统计复算及说明页数字核对，工作区保持干净。13 项[审计测试](fresh-checkout/final-audit-tests.log)和 4 项[既有统计测试](fresh-checkout/final-coursework-summary-tests.log)通过；另一组统计日志见[这里](fresh-checkout/final-summary-tests.log)。这些日志保留当次提交和文件数量，后续提交只添加交付记录；对收到的最新 HEAD 仍可运行总核验命令。
