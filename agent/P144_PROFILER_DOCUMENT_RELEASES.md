# PyTorch 2.6 与 2.7 Profiler 文档对照

新增可选的 PyTorch 2.6 Profiler 来源。索引按版本分别保留文档、段落、引用 URL 和文件哈希。通过固定文章指纹重建 39 个 2.6 文档分块，核验活动选择、Chrome Trace 导出、形状采集开销和调度四项事实的六段引用。两版在这六段核验文本上的哈希一致，对照仍分别引用各自的官方页面。[PyTorch 2.6 Profiler](https://docs.pytorch.org/docs/2.6/profiler.html) · [PyTorch 2.7 Profiler](https://docs.pytorch.org/docs/2.7/profiler.html)

| 重建场景 | 实测结果 |
| --- | --- |
| 原证据目录，分别请求 2.6 与 2.7 的四项事实 | 四题均仅能核验 2.7，返回部分答案。 |
| 新证据目录，同样的四道对照题 | 四题均返回两版完整证据，每题两次查询，无模型调用。 |
| 显式请求 2.6，或在对照中再要求 2.5 | 单版本 2.6 一次查询得到引用。对照仍逐项标注 2.5 缺证。要求所有版本齐全时返回 `insufficient_evidence`。 |
| 常用词检索未指定版本 | 十组查询的返回内容与原证据目录一致。 |

Windows 和 WSL 独立重建后的对照结果一致。五道代表请求受测于实际 HTTP/SSE 服务，已查证引用在 Ollama 不可用时仍能返回。离线重放拒绝互换版本回执和篡改结论所属版本。此次新增来源供服务按需启用，正式独立评测继续使用原文档组合。本轮无新增 GPU 样本和独立评分。[Windows 复核](p144-evidence/probe-windows.json) · [WSL 复核](p144-evidence/probe-wsl.json) · [资料重建与服务入口](../deliveries/profiler-agent/REPRODUCE.md)

```powershell
python -m agent.prepare_demo --docs-via-curl --with-profiler-2-6 --output tmp/release-data-versioned
python agent/p144-evidence/probe.py --base tmp/release-data --expanded tmp/release-data-versioned --output tmp/versioned-profiler-evidence.json
```
