# 升级前关闭任务接纳并排空

已部署接纳控制的实例可以从本机直接操作任务库中的接纳标记。关闭后，新任务登记、新持久入队和立即执行返回 `503 task_admission_paused`，响应含 `Retry-After: 1`。既有队列继续运行。原任务的查询、事件流和幂等登记继续响应。

```powershell
python -m agent.task_admission --store tmp/release-tasks.sqlite close --wait-seconds 30
python -m agent.task_admission --store tmp/release-tasks.sqlite status
```

等待到期时退出码为 3，接纳仍保持关闭。状态中的 `drained` 表示接纳已关闭、持久队列为空且没有有效执行租约。已登记但需要手动处理的任务另列在 `manual_tasks`。关闭状态随 SQLite 备份和恢复保留。停止旧实例并完成候选版预检后，在接纳关闭的状态下启动并检查新实例，确认后执行 `open`。首次引入该功能时，旧实例须先通过现有接入方式停止接收任务。

```powershell
python -m agent.task_admission --store tmp/release-tasks.sqlite open
```

Windows 和 WSL 以相同的历史 Trace 和回环模型替身演练。关闭接纳时队列有两个任务，一个持有有效租约，另有一个只登记的任务。前两个任务完成后，队列和有效租约归零，只登记的任务仍保留。重启后的实例继续拒绝新登记，主动重新开放后登记返回 201。Prometheus 记录的拒绝数与 HTTP 回执一致。[双平台演练回执](../agent/p98-evidence/drain.json)

Compose 可在现有服务容器运行同一模块，将任务库指向 `/state/tasks.sqlite`。可用以下命令在临时任务库复现演练。

```powershell
python -m agent.task_drain_probe --root tmp/release-data --output tmp/task-drain.json
```
