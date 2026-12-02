# 登记证据固定流程与 Agent 对照

本轮扩展固定流程，让它在模型生成前读取指定 Trace、准确版本文档、登记源码和匹配配置。它只按明确的运行 ID 或题目给出的批次、输入和预热条件查询。没有匹配配对或准确版本时，保留真实工具回执。模型使用相同的输出校验，但固定流程的模型不能自行调用工具，答复采用原来的声明格式。

新固定流程与 Agent 在同一 RTX 3090 上交替顺序运行，使用同一 Qwen3 32B、公开 60 题、证据库和预算。共核验 120 个逐题单元。原固定流程引用 P23 的已发布实测，使用相同题集、模型、证据身份和预算，来自另一批运行。

| 指标 | 原固定流程 | 新固定流程 | Agent |
| --- | ---: | ---: | ---: |
| 确定性门槛 | 20/60 | 53/60 | 60/60 |
| Trace 与文档联合题 | 1/13 | 13/13 | 13/13 |
| 三源联合题 | 0/7 | 6/7 | 7/7 |
| 预期拒答 | 9/20 | 20/20 | 20/20 |
| 可回答题的全部标注证据组 | 11/40 | 40/40 | 40/40 |
| 工具 / 模型调用 | 110 / 118 | 134 / 81 | 135 / 49 |
| 单轮 P50 / P95（秒） | 6.61 / 28.37 | 5.88 / 28.37 | 2.22 / 5.55 |

两个新评测臂都获取了 40 道可回答题的全部标注证据组。新固定流程的 7 道失败均出现在取证之后，4 道未通过声明核验，3 道未生成可接受的最终格式。声明核验记录包括回执不匹配、引用未登记和协议证据不足。Agent 在已知路线下还会提供核验过的候选声明，两者结果差异同时包括生成方式。Windows 与 WSL 的取证审计逐字节一致，各通过 117 项回归。
[完整对照](p24-evidence/comparison.json) · [来源审计](p24-evidence/source-audit.json) · [原始输出与清单](p24-evidence/study/)

## 证据和复现

原始库、Windows 重建库和 WSL 重建库分别执行 60 道题的固定取证。每处 134 次调用，工具参数、状态和回执哈希逐项一致。候选配置在三处重新生成一致，同时核对 11 个代表性工具回执。[固定路由复核](p24-evidence/prefetch-rebuild.json) · [候选配置](p24-evidence/evaluation-config.json)

公开题只用于开发对照。40 道独立留出题、人工语义复核和多设备容量仍待验收。独立评测使用候选配置时，按[冻结与复核说明](P23_EVALUATION_INTEGRITY.md)执行，在运行命令中选择 `rag workflow_registered agent_trace_documents`。

```powershell
& $py -m agent.evaluate_answers --root tmp/release-data --db tmp/release-data/evidence.sqlite --corpus tmp/release-data/corpus.sqlite --questions tmp/unified-development/questions.json --labels tmp/unified-development/labels.json --output tmp/registered-comparison --arms workflow_registered agent_trace_documents
& $py -m agent.audit_answer_evidence --run tmp/registered-comparison --questions tmp/unified-development/questions.json --labels tmp/unified-development/labels.json --output tmp/registered-evidence-audit.json
```
