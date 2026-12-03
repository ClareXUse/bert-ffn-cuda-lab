# 工具与上下文预算失败回执

任务因工具次数或上下文预算无法继续时，服务通过 HTTP 状态与 SSE 终态返回 `failed`，CLI 以退出码 4 结束，停止原因仍分别是 `tool_budget_exhausted` 和 `context_budget_exhausted`。回执记录任务上限以及阻断时的计数。此前取得的工具回执与引用来源保存在原始轨迹中。

| HTTP、CLI 和离线核验场景 | Windows 与 WSL 候选结果 |
| --- | --- |
| 双 Trace 需要两次工具调用，预算只允许一次 | 执行前返回失败。记录已用 0 次、需要 2 次、上限 1 次。 |
| 第一条 Trace 查询完成，待执行的第二项超出工具次数 | 返回失败。保留并复算第一条工具回执。 |
| 首次模型调用前，上下文超出 4,000 字节 | 返回失败。实际将发送的消息与工具定义共 10,422 字节，无模型请求。 |
| 取得文档后，下一次模型调用超出 11,100 字节 | 返回失败。记录 12,243 字节并保留完成的文档回执。 |
| 最后一次允许的工具调用已经提供充分证据 | 正常回答并以退出码 0 结束。 |

上下文预算按 UTF-8 序列化的消息和工具定义计量，回执记录两个部分的字节数。离线核验会加上 JSON 外层的三个分隔字节，并核对总字节数、任务上限和停止位置，导出文件无需新增提示词原文。四条失败路径分别通过了篡改上限、篡改计数、删除回执和改标为证据不足的反向测试。旧版导出的回执仍按当时的格式和状态读取。模型替身用于复现这些控制路径，已完成的工具调用使用登记 Trace 和 PyTorch 快照。本轮新增 GPU 性能采样和独立盲评均为 0。[旧版 Windows 回执](p135-evidence/before-windows.json) · [候选 Windows 回执](p135-evidence/after-windows.json) · [候选 WSL 回执](p135-evidence/after-wsl.json)

```powershell
python agent/p135-evidence/probe.py --root tmp/release-data --legacy agent/p135-evidence/before-windows.json --output tmp/task-budget-receipts.json
```
