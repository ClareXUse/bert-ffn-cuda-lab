# Profiler Agent 预览

已核验并导出 100 道公开开发题的评测包。 HTTP 和 MCP 返回相同的比较与文档结果。独立留出评测另行执行。

P00 的 eager 和 Graph 进程 P50 中位数分别为 2.7197 ms 和 1.3097 ms。以 eager 为分母的相对变化为 -51.8449%。 [比较回执](receipts/registered-comparison.json)

| 场景 | 终态 | 工具调用 | 模型调用 |
| --- | --- | ---: | ---: |
| [未登记的 GPU Event P99](receipts/unregistered-p99.json) | `insufficient_evidence` | 2 | 0 |
| [部分 Trace 指标](receipts/partial-trace.json) | `partial_answer` | 1 | 0 |
| [模型三源联合核对](receipts/joint-p00.json) | `answered` | 6 | 1 |

[预检报告](preflight/preflight.json) · [评测配置](preflight/evaluation-config.json)
