# Windows 上的模型请求截止时间

Windows 客户端现在使用高精度计时对象等待 Ollama 请求。在模型请求达到截止时间后，Agent 保存超时轨迹，连接清理由原来的 I/O 工作线程收尾。任务继续检查同一个单调时钟预算。没有高精度等待功能的平台沿用套接字中断。已安装的 LangGraph 版本在进程启动时读取，避免每次返回结果时重新扫描包元数据。[Windows 计时对象文档](https://learn.microsoft.com/en-us/windows/win32/api/synchapi/nf-synchapi-createwaitabletimerexw)

回环模拟服务分别发送慢响应头、慢响应体、截止前无数据、临近截止的合法 JSON 和 JSON 数组。旧版 `6d9f307`、Windows 候选与 WSL 候选各运行 204 次。每次传入 80 ms 总预算。下表统计从调用 Agent 到结果返回的实际用时，单位 ms。慢响应头和体各 41 次，其中各有一次并发采样。截止前无数据有 40 次。P95 使用最近秩。

| 模拟响应 | Windows 旧版 P50 / P95 | Windows 候选 P50 / P95 | WSL 候选 P50 / P95 |
| --- | ---: | ---: | ---: |
| 分段发送响应头 | 94.67 / 125.15 | 81.26 / 82.22 | 81.32 / 82.06 |
| 分段发送响应体 | 93.73 / 123.62 | 81.19 / 81.95 | 81.17 / 81.99 |
| 截止前无数据 | 93.83 / 105.19 | 81.29 / 82.59 | 81.20 / 81.92 |

Windows 候选的 122 个慢响应都留下了 `model_timeout` 轨迹，最慢一次在 86.05 ms 返回。两端的 JSON 数组各 40 次，均记录为 `model_response_invalid`。临近截止的合法响应在 Windows 处理 41/42 次，余下一次在调用开始后 91.10 ms 才准备好发送。WSL 处理了 42/42 次。并发用例结束后，没有模型 HTTP 工作线程滞留。80 ms 是模型请求预算，任务返回仍包含少量结果封装与调度时间。[Windows 旧版原始结果](p130-evidence/before-windows.json) · [Windows 候选原始结果](p130-evidence/after-windows.json) · [WSL 候选原始结果](p130-evidence/after-wsl.json)

另用固定的 Qwen3 32B 在 Windows 上运行一项已知文档查询。它完成三次模型请求和一次 `search_docs` 工具调用，输出对 `torch.cuda.Event(enable_timing=...)` 的解释及官方文档引用，工具回执通过登记来源复算。这一项验证真实模型链路。本轮新增 GPU 性能采样和独立盲评均为 0。[真实模型轨迹](p130-evidence/live-model-trace.json)

```powershell
python agent/p130-evidence/probe.py --samples 40 --output tmp/model-http-deadline.json
python agent/p130-evidence/live_model.py --root tmp/release-data --output tmp/model-http-live.json
```
