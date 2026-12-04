# 执行总预算耗尽的终态和回执

旧版在任务执行总预算耗尽时返回 `insufficient_evidence`，客户端退出码为 0，并把已到期任务导出为答复。候选版通过 HTTP 任务状态和 SSE 终态报告 `failed`，原因保留为 `time_budget_exhausted`。CLI 以退出码 4 结束并持久化原始工具轨迹。再次对同一终态任务调用 `resume` 时，服务返回 `scheduled=false`。

| 回环实测 | Windows 旧版 | Windows 与 WSL 候选 |
| --- | --- | --- |
| Trace 查询完成后，模型在 2.5 秒总预算内没有返回 | `insufficient_evidence`，退出码 0 | `failed`，退出码 4。离线复算成功的 Trace 回执。 |
| 工具子进程在 300 ms 总预算内没有返回 | `insufficient_evidence`，退出码 0 | `failed`，退出码 4。保留 `tool_timeout` 回执。 |
| 查询同一登记 Trace 的 SM occupancy，查询正常完成 | `insufficient_evidence`，退出码 0 | `insufficient_evidence`，退出码 0。离线复算该 Trace 的缺证记录。 |

两条失败路径都生成 `profiler-task-failure/1`。核验器在服务关闭后按原任务预算和执行时间检查到期，并追溯已经取得的工具证据。把执行时间改为低于预算后，两个失败回执都会被拒绝。旧版封存的两条到期回执仍可按原格式读取并复算。模型和慢工具使用故障注入。登记 Trace 来自历史 3090 数据，本轮没有重新生成实验或增加独立盲评。[旧版 Windows 回执](p131-evidence/before-windows.json) · [候选 Windows 回执](p131-evidence/after-windows.json) · [候选 WSL 回执](p131-evidence/after-wsl.json)

```powershell
python agent/p131-evidence/probe.py --root tmp/release-data --legacy agent/p131-evidence/before-windows.json --output tmp/execution-deadline-receipts.json
```
