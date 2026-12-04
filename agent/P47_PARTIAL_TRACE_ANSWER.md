# 混合 Trace 请求返回已核验数值和证据缺口

同一登记 Trace 能回答一部分指标时，Agent 返回 `partial_answer`，并在同一应答中显示有依据的数值和缺失字段。例如，请求 Kernel 事件数、区间并集、SM 占用率与显存带宽时，实际返回 **639 个事件**和 **26,333.232 µs** 的区间并集，并指出登记摘要缺少后两项。三份引用与缺证回执来自同一次工具调用。请求的全部指标缺失时，仍返回带回执的 `insufficient_evidence`。[HTTP 记录](p47-evidence/http.json)

评测 v14 复算部分应答的数值、单位、显示文本、来源及缺失字段。程序用同一工具事件核对两部分，并验证保存的请求范围。对 2 道历史混合题的 8 个封存单元重评分，旧候选流程的 4 个单元通过旧的整题缺证评判，8 个单元均未通过新门槛。历史评分仍可按原标签复算。[封存对照](p47-evidence/archive-audit.json) · [评分口径](eval/RUBRIC.md)

| 真实工具与 Qwen3 32B 对照 | Agent | 固定登记证据流程 |
| --- | ---: | ---: |
| 确定性整题通过 | 8/8 | 8/8 |
| 部分应答通过 | 4/4 | 4/4 |
| 纯缺证通过 | 3/3 | 3/3 |
| 完整应答通过 | 1/1 | 1/1 |

两组使用相同的登记证据，逐题工具回执一致。每道混合题各用一次实际取证工具，无模型调用。Windows 本机另核对三个 HTTP 任务，包含一题未提供来源提示的中英混写请求。三题均经 SSE 收到 `finished`，重新提交 resume 后复用保存的结果，其他会话读取返回 404。[真实工具对照](p47-evidence/live/summary.json) · [跨平台核验](p47-evidence/verification.json)

Windows 和 WSL 各通过 170 项测试，预检覆盖 100 道公开题、4 道部分应答及 18 个缺证目标。部分应答当前适用于同一登记 Trace 的实验指标，明确要求文档或代码证据的联合任务沿用既有核验路径。独立留出和人工评审仍为零。[发布预检](p47-evidence/preflight.json) · [API 状态说明](P09_SERVICE.md#调用)

```powershell
python -m unittest agent.tests.test_trace_requests agent.tests.test_task_store
python -m agent.audit_partial_trace --output tmp/p47-archive-audit.json
python -m agent.release_preflight --root tmp/release-data --output tmp/p47-preflight
```
