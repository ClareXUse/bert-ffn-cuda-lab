# 在线任务库备份和恢复

备份工具使用 SQLite 在线备份接口读取同一个 WAL 快照，生成独立数据库文件。发布前检查完整性、外键和任务库基础结构，并登记文件字节数、SHA256 和表行数。恢复工具核对搬运到临时位置的文件，再将其发布到新路径。原数据库可以继续接收请求。[操作命令](README.md#备份和恢复任务库)

Windows 和 WSL 各做了一次本地 HTTP 演练。备份时源服务仍运行，两个任务的记录已经提交到 WAL，主数据库文件单独打开仍查不到它们。工具恢复出当时的两个任务和两个会话。一个任务已完成，另一个已创建并等待提交。备份后的新任务仍只存在于源服务。

| 恢复后检查 | Windows | WSL |
| --- | --- | --- |
| 旧会话读取原完成结果 | 通过 | 通过 |
| 原请求 ID 继续复用原任务 | 通过 | 通过 |
| 从原 SSE 游标只收到新增事件 | 通过 | 通过 |
| 其他会话查询返回 404 | 通过 | 通过 |
| 恢复的待提交任务正常完成 | 通过 | 通过 |

两边各通过 196 项测试。Windows 生成的备份也在 WSL 恢复，恢复文件 SHA256 与包内记录一致。测试还覆盖了租约到期后读取原检查点、拒绝被改动的备份、拒绝占用已有路径和拒绝无关 SQLite 库。演练中的两个任务均由工具回执明确缺证，无模型生成。备份演练针对隔离任务库，测试过程没有迁移实际部署的任务数据。[HTTP 演练](../agent/p56-evidence/http.json) · [核验记录](../agent/p56-evidence/verification.json)

```powershell
python -m unittest agent.tests.test_task_backup
python agent/p56-evidence/restore_http.py --root tmp/release-data --workdir tmp/p56-http --output tmp/p56-http.json
```
