# 独立模型端口与故障隔离

同一台主机可以运行多个独立的 Profiler 服务。各实例配置自己的 API 端口、任务库和 Ollama 端口，共用一份只读证据。服务的模型就绪探测、任务准入和生成都访问同一个指定的回环端口，并核对登记的模型 digest。客户端用分配到该实例的会话和任务游标继续操作。

| 双实例回环验证 | 观察结果 |
| --- | --- |
| A 的生成请求停在模型替身内 | B 经独立进程与模型端口完成同一诊断，A 此时仍在运行 |
| A 的后端报告错误 digest | A 的模型就绪返回 503，执行阶段也拒绝该模型。B 的就绪返回 200，继续完成诊断 |
| A 恢复正确 digest | 同一任务续跑，复用已保存的工具调用和引用 |
| 共用只读证据 | 四次完成的诊断都引用同一登记 Trace，返回 639 个 Kernel 事件。两侧直接查询的回执也一致 |
| 跨实例请求 | 外部任务返回 404，另一实例签发的凭据返回 401 |

Windows 运行两份独立 SQLite 任务库与两个真正的 HTTP 服务进程。可控的 Ollama 协议替身负责生成和错误注入。Linux CI 运行同一个双实例探测，并另用实际 Compose 验证 11436 端口上的空 Ollama 及恢复流程。该组试验验证独立部署与故障隔离，实际多设备并发容量仍待测量。[Windows 回执](../agent/p73-evidence/windows-model-isolation.json)

直接运行服务时使用 `--model-port` 或 `PROFILER_MODEL_PORT`，默认端口为 11434。对各实例使用不同的 `--port`、`--store` 和 `--model-port`，并让各 Ollama 进程绑定对应的 `OLLAMA_HOST=127.0.0.1:<端口>`。使用 `agent.tasks run` 恢复实例的任务时，沿用对应的模型端口。

```powershell
python -m agent.model_isolation_probe --root <prepared-evidence> --output tmp/model-isolation.json
```
