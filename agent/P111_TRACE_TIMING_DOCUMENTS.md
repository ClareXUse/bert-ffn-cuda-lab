# Trace、计时与官方文档的联合核验

同一项任务现在可以分别核对指定 Profiler Trace、历史计时对照和固定版本的 PyTorch 文档。三部分分别绑定原工具回执。缺少 SM 占用率、端到端 P99.9 或指定文档版本时，仍返回其余已证实的内容，并列出缺证的范围。三项都缺证时，返回三类缺证回执。一时未能核对文档摘录或工具执行超时时，不会把故障解释成资料库确实缺少该字段。

| 相同的公开开发题与协议替身 | 上版通过 | 候选通过 |
| --- | ---: | ---: |
| 三项均有登记证据 | 0/2 | 2/2 |
| 部分请求有证据 | 0/4 | 4/4 |
| 三项均未登记所求字段或版本 | 0/1 | 1/1 |

Windows 和 WSL 的结果逐字节一致。候选在实际 HTTP/SSE 链路和固定检索流程中生成相同答复。控制实验拒绝换绑文档工具回执、错误的缺证版本标注，以及超出当前范围或预算不足的联合路由。此前的 Trace 与计时联合对照结果保持一致。[上版](p111-evidence/before.json) · [候选](p111-evidence/after.json)

同一道完整题用固定 Qwen3 32B 对照时，旧版生成了两次，把 P95 填入单位字段，计时工具拒绝了请求。候选版按毫秒取得历史计时，并核对 P95、Trace 和 PyTorch 2.7 文档。候选版对缺少 PyTorch 2.5 文档的题也返回带回执的部分答复。两道候选题的模型生成次数为零。[旧版实际环境回执](p111-evidence/live-before-receipts.json) · [候选实际环境摘要](p111-evidence/live-qwen.json) · [候选原始工具与事件回执](p111-evidence/live-receipts.json)

所有计时均来自已登记的历史数据。本轮新增 7 道公开开发题，公开包达到 133 道。更新后的独立命题包仍含 73 条运行、七个证据组和六个官方文档条目。正式留出题和盲评仍待交付。[独立命题包](p111-evidence/holdout-authoring.zip)

```powershell
python agent/p111-evidence/probe.py --root tmp/release-data --output tmp/trace-timing-docs.json
```
