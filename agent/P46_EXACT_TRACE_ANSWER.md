# Trace 只显示所请求的指标

用户只问 Kernel 事件数时，旧回答还会显示累计时长、区间并集和窗口空档。本轮让核验层根据题面筛选应答字段。单指标请求只显示该项，多指标请求保留全部所问项目。统览请求仍可以读到四项指标。完整工具回执、来源哈希和引用仍保存，文档联合回答继续核对文档事实。时长和空档只附与该计时口径相关的限制。

评测器 v13 为 13 道公开应答题核对确切字段范围。程序从指定运行的工具回执重建应答行和显示文本，再核对数值及单位。封存的 P26 两批共 96 个答案单元。旧评分下通过的 48 个应答单元都报告了额外字段，复算后均未通过新范围检查。另 48 个拒答单元的评分一致。篡改回执编号或在显示文本加入额外数值也会被拒绝。[封存对照](p46-evidence/archive-audit.json) · [评分口径](eval/RUBRIC.md)

| 真实工具与模型对照 | Agent | 固定登记证据流程 |
| --- | ---: | ---: |
| 确定性整题通过 | 15/15 | 15/15 |
| 精确字段应答 | 13/13 | 13/13 |
| 混合指标缺证拒答 | 2/2 | 2/2 |
| 工具调用 / 模型调用 | 18 / 13 | 18 / 16 |

两种流程使用同一 Qwen3 32B 配置和登记证据，15 道题的工具回执逐题一致，含三个 Trace 与 PyTorch 文档联合请求。另通过 Windows 上的本机 HTTP 提交、恢复并读取三个实际任务。无来源提示的计数题只显示 639 个 Kernel 事件，双指标题保留两个数值，混合缺证题保留 SM 占用率的缺证回执。[Agent 轨迹](p46-evidence/live/summary.json) · [固定流程轨迹](p46-evidence/fixed/summary.json) · [HTTP 回执](p46-evidence/http.json)

Windows 和 WSL 各通过 168 项测试。98 道公开题的题面哈希与 P45 一致，预检还核对了 44 个 Trace 数值目标、16 个缺证目标和 11 个代表性工具回执。以上为公开开发题，独立留出与实际人工评审均为零。同一请求同时索要可用和缺失字段时，现有接口仍返回一次带回执的缺证结果。[预检](p46-evidence/preflight.json) · [跨平台核验](p46-evidence/verification.json)

```powershell
python -m unittest agent.tests.test_trace_requests
python -m agent.audit_trace_field_scope --output tmp/p46-archive-audit.json
python -m agent.release_preflight --root tmp/release-data --output tmp/p46-preflight
```

两组实跑使用 `trace-coverage-01` 至 `trace-coverage-12`、`trace-coverage-21-mixed`、`trace-coverage-22-mixed-zh` 和 `trace-phrasing-exclude`。题目及标签来自预检生成的 `development/`。保留上述 15 项后，可用 `agent.evaluate_answers` 分别运行 `agent_trace_documents` 与 `workflow_registered`。[评测命令](../deliveries/profiler-agent/REPRODUCE.md#审查端独立评测)
