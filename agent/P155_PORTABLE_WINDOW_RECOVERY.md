# 导出 Trace 联合诊断的重试记录

离线摘要现在可把第一次失败、重试结果和最终引用对应到各次工具调用。导出的任务包还会核验重试前的检查点，并展示恢复时已保存的工具尝试数。旧候选的摘要省略了这些关系，把恢复事件中的尝试数从 2 改成 0 后，离线校验仍然通过。[重试运行规则](P154_TRACE_WINDOW_RECOVERY.md)

| 复核场景 | 结果 |
| --- | --- |
| 文档工具首次超时，第二次成功 | 第 2 次调用超时，第 3 次调用恢复，Trace 引用来自第 1 次调用，文档引用来自第 3 次调用 |
| 文档工具两次都超时 | 摘要保留第 1 次调用的两条 Trace 引用，标记第 3 次调用仍超时 |
| 保存待重试状态后中断并恢复 | 导出记录显示恢复时已有 2 次工具尝试，恢复后只执行第 3 次调用 |

两次本地 HTTP 任务通过正常客户端写入日志，再导出并离线复核。另验证了一份从中断任务的真实 SQLite 日志导出的记录。修改恢复尝试数、恢复节点、待重试检查点或重试身份等五种篡改，在重算文件内的哈希后仍被拒绝。摘要显示引用 ID 和回执哈希，隐藏任务原文和运行 ID。独立诊断效果仍待外部双人盲评。[复核记录](p155-evidence/audit.json)

```powershell
python -m agent.task_evidence verify --input <任务包> --expected-sha256 <导出时记录的哈希> --root <证据目录>
python -m agent.observability --receipt <任务包> --output tmp/portable-window-summary.json
python agent/p155-evidence/probe.py --root <证据目录> --http --output tmp/portable-window-recovery.json
```
