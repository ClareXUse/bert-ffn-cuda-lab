# HTTP 拒绝原因与运维汇总

旧服务的请求追踪只记录 HTTP 状态和通用错误标记。P43 在服务发送错误响应时，将允许记录的错误码与该请求关联，并为 span 记录结束时间。`agent.request_health` 从本地 JSONL 读取请求记录，按状态、原因和路由汇总。每条路由同时给出请求时长的样本数、P50 和最近秩 P95。输出字段为已登记的路由模板、受控错误码、计数和耗时。

实际 HTTP 对照用一个本机服务及四个会话。阻塞执行槽后交错提交任务，并在另一个会话达到请求次数上限。旧版和新版的 HTTP 响应相同。Windows 和 WSL 各验证了一组旧版和新版。

| 客户端响应 | 旧追踪 | P43 追踪 | 每轮数量 |
| --- | --- | --- | ---: |
| 429 会话队列已满 | 未分类 | `session_queue_full` | 1 |
| 429 请求次数到限 | 未分类 | `rate_limited` | 1 |
| 503 全局队列已满 | 未分类 | `queue_full` | 1 |
| 503 尝试立即执行时执行槽已占用 | 未分类 | `worker_busy` | 1 |
| 401 缺少授权 | 未分类 | `unauthorized` | 1 |
| 404 跨会话读取 | 未分类 | `not_found` | 12 |

两端的 17 个拒绝均能与实际响应逐项对上。探针还核对路由和汇总中的私有字段过滤，Windows 和 WSL 各通过 161 项测试。Linux Compose CI 从实际挂载的追踪卷确认全局队列和会话队列的拒绝原因。[Windows 对照](p43-evidence/windows-candidate.json) · [WSL 对照](p43-evidence/wsl-candidate.json) · [复核记录](p43-evidence/verification.json)

`--since` 按 span 结束时间筛选。历史记录缺少结束时间时，在全文件汇总中保留计数，在时间窗汇总中显示为排除。读正在写入的文件时，汇总按开始读取时的文件大小取样，未完整写入的末行通过 `incomplete_tail` 标记。请求汇总的分母是已写入的 HTTP spans，任务状态与排队耗时仍由[任务库运维汇总](P42_TASK_HEALTH.md)提供。

```powershell
python -m agent.request_health --spans tmp/release-agent-spans.jsonl --output tmp/request-health.json
python -m agent.request_health_probe --workdir . --output tmp/p43-request-health.json
```

探针使用临时任务库和本机执行槽替身。对照旧版时，将 `--workdir` 指向旧版工作树并添加 `--baseline`。部署参数见[部署说明](README.md)。
