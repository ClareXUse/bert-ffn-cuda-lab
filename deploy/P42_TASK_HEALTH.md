# 持久任务库的运维汇总与故障恢复实测

新增 `agent.task_health`，从运行中的 SQLite 任务库取得只读快照。报告区分仅登记、已入队、已开始以及等待重试。终止原因从持久事件得到，排队超时、模型超时和主动取消分别计数。报告只输出汇总，适合保存在运维回执中。

默认统计过去一小时登记的任务。`--since` 可改登记起点，必须带时区。全局队列深度包含观察窗口之前登记而仍占位的任务。`dispatch_to_first_start` 采用首次开始前最后一次持久入队事件。`dispatch_to_queue_timeout` 使用该次入队到过期的间隔。`first_start_to_terminal` 是首次执行到终止的墙钟时间，包含恢复等待。`created_to_terminal` 从登记起算。每段各自报告样本数、P50 和最近秩 P95，空样本显示 `null`。HTTP 429 与 503 继续由请求追踪记录。

## 六任务恢复演练

测试通过实际 HTTP 服务登记任务。一个模型请求由回环替身暂时阻塞，另一个任务在队列中到期。模型槽释放后，第一个请求记录模型超时，另一个已入队请求正常完成。服务随后切换到一个拒绝连接的模型端点，提交一条可恢复的 Trace 查询。报告将它记为 `waiting_for_retry`，同时记录一次 `model_unavailable`，当时全局队列深度为零。

恢复时用同一任务 ID 继续，复用一个工具回执，核对到 639 个 CUDA kernel 事件。Windows 恢复阶段使用真实 Qwen3 32B，WSL 使用回环协议替身。首次真实恢复试验没有成功应答，复测使用固定的公开 Trace 题和 30 秒模型预算。[Windows 实测](p42-evidence/windows-live.json) · [WSL 受控实测](p42-evidence/wsl-fixture.json)

| 最终快照 | 两端各自的结果 |
| --- | ---: |
| 登记任务 | 6 |
| 正常完成 | 2 |
| 主动取消 | 1 |
| 排队超时 / 模型超时 | 各 1 |
| 仅登记 | 1 |
| 恢复任务 / 恢复次数 | 各 1 |
| 入队到首次开始 / 入队到过期的耗时样本 | 3 / 1 |
| 首次开始到终止 / 登记到终止的耗时样本 | 3 / 5 |

四段统计均用实际 SSE 事件独立复算。报告输出检查了问题、回答、会话凭证和任务 ID 的暴露。Windows 和 WSL 各通过 160 项测试，Compose CI 也从实际挂载的任务卷读取汇总。[复核记录](p42-evidence/verification.json)

```powershell
python -m agent.task_health --store tmp/release-tasks.sqlite --output tmp/task-health.json
python -m agent.task_health_probe --root tmp/release-data --db tmp/release-data/evidence.sqlite --corpus tmp/release-data/corpus.sqlite --output tmp/p42-task-health.json
```

探针默认用回环替身，添加 `--live-model` 可对本机 Ollama 验证最终恢复。证据目录按[交付入口](../deliveries/profiler-agent/REPRODUCE.md)准备，Compose 运行方式见[部署说明](README.md)。
