# 模型槽忙时的排队等待上限

旧版在模型请求持续占用执行槽时，会把尚未开始的任务留在有限队列，直到有执行位或客户端取消。P39 给 `POST /v1/tasks/{task_id}/resume` 增加可选的 `queue_wait_seconds`。SQLite 为本次入队记录截止时间，重复提交沿用原截止时间。任务尚未开始且已过期时，服务释放队列位置，并通过任务查询和 SSE 返回 `queue_wait_timeout`。获取执行租约时再次检查截止时间，逾期的任务直接结束。

用同一个回环模型协议替身阻塞一个请求，再提交 15 个等待上限为 1.5 秒的任务。三轮首次追加一个请求均收到 `503 queue_full` 和 `Retry-After: 1`。现有队列容量是 16，含尚未完成的执行任务。下表计时起点为服务写入入队事件，终点为写入排队超时事件。

| 实测 | 执行槽释放前的排队超时数 | 追加请求 | 排队超时事件范围 |
| --- | ---: | --- | ---: |
| Windows 旧版 | 0/15 | 503，取消后才接纳 | — |
| Windows P39 | 15/15 | 202，执行槽仍忙 | 1.572–1.844 秒 |
| WSL P39 | 15/15 | 202，执行槽仍忙 | 1.508–1.530 秒 |

新旧服务的原占用请求和后续接纳请求均能结束；15 个等待任务在观测时均未调用模型。P39 的重复提交将参数改为 30 秒，仍沿用原 1.5 秒。正常调度扫描周期为 0.5 秒，SSE 记录还受 SQLite 事务可用性影响。排队上限在获取租约时结束，已开始的任务继续使用独立的执行预算。数据库重开、截止时刻争用和跨会话访问均有回归覆盖。[Windows 旧版](p39-evidence/windows-baseline.json) · [Windows P39](p39-evidence/windows-candidate.json) · [WSL P39](p39-evidence/wsl-candidate.json)

Windows 上另外对真实 Qwen3 32B 发出一次带 3 秒上限的注册 Trace 查询。入队至开始为 89.3 ms，执行一次模型调用和一次工具调用，事件数 639 的证据检查通过。两端各通过 155 项测试。突发试验的范围为单模型槽和固定到达量，记录过期、接纳及工具调用。[真实 HTTP 回执](p39-evidence/windows-live.json) · [复核记录](p39-evidence/verification.json)

```powershell
python -m agent.queue_deadline_probe --workdir . --root tmp/release-data --db tmp/release-data/evidence.sqlite --corpus tmp/release-data/corpus.sqlite --output tmp/p39-burst.json
```

命令使用临时任务库和本机回环替身，按[交付复现](../deliveries/profiler-agent/REPRODUCE.md)准备证据目录。对照旧服务时，将 `--workdir` 指向旧版工作树并添加 `--baseline`。正式部署可参照[可复现部署](README.md)调用可选上限。
