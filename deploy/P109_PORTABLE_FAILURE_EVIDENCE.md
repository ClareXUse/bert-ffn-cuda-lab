# 失败任务复现与离线审查

客户端已经同步服务端终态回执时，`failed` 和 `cancelled` 任务可以用现有命令导出。客户端退出码为 4 时仍会保存终态和事件，可以直接使用同一份 SQLite 日志。正在运行或等待重试的任务须先取得终态。

```powershell
python -m agent.task_evidence export --journal tmp/client-task.sqlite --output tmp/task-failure.json
python -m agent.task_evidence verify --input tmp/task-failure.json --expected-sha256 SHA256_FROM_EXPORT --root tmp/release-data
```

验证结果记录终态原因、已调度和已恢复的模型重试、原始模型错误以及观测到的工具事件数。`trace_available` 表明任务是否保存了原始轨迹。对于开始前的取消，事件回执足以核对取消过程，原始轨迹字段报告为缺失。保有原始工具回执的任务可以用 `--root` 对照登记资料重跑。故障导出使用独立格式，既有答复文件沿用原格式。失败和取消各计入对应的服务终态。

同一条集成命令在隔离的本地端口启动模型协议替身和真实 HTTP 服务，记录模型多次未安装、上游返回 HTTP 502、任务启动前取消和重试等待中取消。重试耗尽另建一个任务再运行一次，并比较两次导出的故障原因、重试次数与工具回执核对结果。服务关闭后才执行导出、校验和资料库重跑。故障注入只使用临时日志和本机替身，没有新增 GPU 跑分。

修改前 5 份日志均无法导出，修改后 5 份均通过。Windows 和 WSL 的结果逐字节一致，覆盖 51 个事件和 4 条可重跑的工具回执。对照验证均拒绝被改写的重试序号、终态原因和工具数量，以及被改标为缺证答复的 HTTP 故障。

```powershell
python agent/p109-evidence/probe.py --root tmp/release-data --output tmp/task-failure-export.json
```

[修改前](../agent/p109-evidence/before.json) · [修改后](../agent/p109-evidence/after.json)
