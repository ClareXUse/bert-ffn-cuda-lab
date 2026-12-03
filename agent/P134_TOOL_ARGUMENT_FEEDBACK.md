# 工具参数反馈提供可直接使用的约束

旧版在 `search_docs.limit` 超限时只报出字段名。候选版从同一个工具 schema 读取字段类型、范围和允许值。反馈会注明 `limit` 必须是 1 到 3 的整数，也可提示必填字段、字符串长度和允许的枚举。未知字段提示从登记 schema 列出允许字段。错误消息不复制提交的值和未知字段名，非法调用在检索执行前被拒绝。

使用固定的 Qwen3 32B，在 Windows 上对同一道 PyTorch 2.7 profiler 调度问题各运行一次。题面、工具集合、证据库和预算相同。模型自主提交更正后的参数。

| 观察项 | 旧版 | 候选版 |
| --- | --- | --- |
| 模型提交的 `limit` | 10、5、5 | 10、2 |
| 工具实际执行 | 0 次 | 1 次，工具回执可复算 |
| 任务终态 | `no_new_evidence` | `answered` |
| 最终引用 | 无 | 指向 PyTorch 2.7 的 `torch.profiler.schedule` |

Windows 和 WSL 对七个工具运行了 12 组非法请求。HTTP 返回 422，MCP 返回相同的错误码与消息。单独核验的根类型错误会要求 JSON 对象。更正请求在两种协议返回相同证据，任务的 SSE 和原始轨迹均保留先拒绝、后成功的次序。模型替身用于接口反复核验。真实模型对照各一条，新增 GPU 性能采样和独立盲评均为 0。[旧版真实模型轨迹](p134-evidence/live-model-before.json) · [候选真实模型轨迹](p134-evidence/live-model-after.json) · [Windows 接口复测](p134-evidence/after-windows.json) · [WSL 接口复测](p134-evidence/after-wsl.json)

```powershell
python agent/p134-evidence/probe.py --root tmp/release-data --output tmp/tool-argument-feedback.json
python agent/p134-evidence/live_probe.py --root tmp/release-data --output tmp/live-tool-argument-feedback.json
```
