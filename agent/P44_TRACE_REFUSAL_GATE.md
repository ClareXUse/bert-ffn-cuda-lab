# 缺证拒答的登记 Trace 回执评分

原评测将 12 道 Trace 缺证题标为应拒答，程序主要核对回答状态。用新门槛复核时，标注指定运行、缺失字段与源 Trace 的 SHA-256。评测先从登记证据核验标签，再检查拒答指向的工具事件和所述缺失字段。标注与回执共同约束源哈希，两个位置同时改写也会被拒绝。

两批封存的 P26 公开答案共 96 个单元。冻结的旧标签可复算原评分。下面只列每批 24 个应拒答单元的通过数，另有 48 个应答单元的评分保持一致。

| 封存批次 | 旧标签通过 | 绑定回执后通过 |
| --- | ---: | ---: |
| P26 基线 | 15/24 | 0/24 |
| P26 候选 | 24/24 | 24/24 |

对一个真实归档拒答改动回执，覆盖移除回执、错运行、错字段、错位置、错摘要哈希，以及答案和回执一起替换哈希。六项均被新门槛拒绝。另将错误哈希写入标签，登记证据核验也拒绝该标签。Windows 与 WSL 的封存复算逐字节一致，各通过 162 项测试。[封存复算](p44-evidence/archive-audit.json) · [跨平台复核](p44-evidence/verification.json)

Windows 上重跑三道公开题。SM 占用率和端到端 P95 的两道缺证题各用一次工具调用验证拒答，Qwen3 32B 用一次生成回答 kernel 事件计数题。三题均通过确定性评分。公开题总数仍为 93，其中 12 道带有新的缺证标注。独立留出和人工评分均为零，文本是否恰当仍由评审检查。[真实请求](p44-evidence/live/summary.json) · [当前候选配置](p44-evidence/evaluation-config.json)

```powershell
python -m agent.audit_trace_refusal_gate --output tmp/p44-trace-audit.json
```

预检和正式评测均从登记 Trace 核对这类标签。审查端可在 `trace_refusal` 写入 `run_id`、`missing_metrics` 与 `original_trace_sha256`，再按[交付流程](../deliveries/profiler-agent/REPRODUCE.md)冻结输入。
