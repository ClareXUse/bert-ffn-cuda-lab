# 任务备份压缩与续跑核验

新增的压缩命令从已核验的备份生成一个新的私有备份。只有已回答、部分回答或明确拒答的任务，在检查点到达流程终态、最终结果含相同工具轨迹且任务没有在排队或持有租约时，才移除其检查点。失配的检查点、取消和失败记录以及待续跑的检查点继续保留。SQLite 在副本中重排数据库页并回收空闲空间，随后重新核对完整性、外键、行数和 SHA-256。[SQLite VACUUM](https://www.sqlite.org/lang_vacuum.html)

Windows 和 WSL 各用同一份登记证据执行 64 个重复的无模型诊断任务，另外在一个任务写入首个工具回执后中断。两边的备份从 **2,297,856 字节降到 749,568 字节**，减少约 **67%**。64 个终态检查点被清除，中断任务的检查点与压缩前逐字节一致。该比例受任务结果及检查点大小影响，数据来自隔离演练。[Windows 回执](../agent/p84-evidence/windows-http.json) · [WSL 回执](../agent/p84-evidence/wsl-http.json)

恢复压缩后的副本，启动实际 HTTP 服务并用原会话访问。原请求 ID 仍返回原任务，原 SSE 游标只收到后续事件，其他会话读取仍返回 404。中断任务从一个已保存工具回执继续，整个历史中只记录一次 `list_runs` 和一次 `compare_runs`。原备份校验仍通过。没有改动正在使用的数据库，也没有运行 GPU 测量。

```powershell
& $py -m agent.task_backup compact --snapshot tmp/private-task-snapshot --output tmp/private-compacted-snapshot
& $py -m agent.task_backup verify --snapshot tmp/private-compacted-snapshot
& $py agent/p84-evidence/rehearse.py --root $evidence --output tmp/compact-backup-audit.json
```

需要将副本带回服务时，先还原到新库路径，复核结果后再按部署流程切换。[备份和恢复说明](README.md#备份和恢复任务库)
