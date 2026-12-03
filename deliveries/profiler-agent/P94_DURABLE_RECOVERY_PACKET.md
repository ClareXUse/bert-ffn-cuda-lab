# 离线复核任务恢复与客户端续读

审查包 v6 收录任务库恢复和客户端重开的原始 HTTP 回执、SSE 事件、终态答复与本地日志。服务端追踪记录经过校验的事件游标，便于复核客户端发出的第一条续读请求。

| 演练 | 离线复核项 |
| --- | --- |
| 任务库短暂消失 | 登记与终态的任务 ID、HTTP 503 和退避、恢复后追加的 5 条事件、历史 Trace 的部分应答 |
| 客户端被终止后重开 | 中断前日志与服务事件前缀、实际续读游标 5、最后游标 7、唯一调度、客户端与服务的终态一致 |

两条任务的取证回执用发布预检登记的同一 Trace 摘要校验。客户端场景使用一次回环模型替身生成，任务库恢复场景的模型调用次数为零。审查程序在禁用网络和子进程后重放。四组重新计算包内摘要的修改仍会被拒绝，分别涉及续读游标、HTTP 503、客户端日志和 Trace 数值。[任务库恢复](../../deploy/P92_TASK_STORE_REAPPEARANCE.md) · [客户端恢复](../../deploy/P93_DURABLE_TASK_CLIENT.md)

在包所对应的候选提交运行以下命令。使用 CI 提供的外层 SHA-256 以及候选提交核验压缩包，可获得聚合结果与拒绝记录。

```powershell
python deliveries/profiler-agent/p94-evidence/rehearse.py --packet tmp/profiler-review-packet.zip --commit <candidate-commit> --sha256 <archive-sha256> --output tmp/durable-recovery-verification.json
```
