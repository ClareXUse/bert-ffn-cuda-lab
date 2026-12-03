# 证据服务和模型的就绪检查

旧版 `/health` 在索引移走后仍返回 200，且两个就绪接口均返回 404。现在部署可以分别判断证据工具和登记模型是否就绪。Compose 的 profiler 容器使用证据就绪，模型停机时仍可完成基于登记回执的请求。

| 接口 | 检查内容 | 失败时 |
| --- | --- | --- |
| `GET /health` | HTTP 进程存活 | 进程或端口不可达 |
| `GET /ready` | 证据根、实验索引、语料索引和任务库的最小只读查询 | 503 及对应依赖代码 |
| `GET /ready/model` | 证据依赖、Ollama 可达性、登记模型的 digest 和工具能力、其他模型占用 | 503 及对应依赖代码 |

就绪响应只包含依赖状态和受控代码。检查结果缓存一秒，并发请求共享同一次检查。模型检查共享一秒的总预算且只访问元数据。实际任务仍有自身的预算、证据校验和排队限制。OpenTelemetry 汇总可分别识别两个路由的依赖就绪故障。

Windows 使用同一份历史证据目录做前后对照，直接计时比较的 HTTP 响应哈希一致。模型停机、空清单、digest 不符、其他模型占用和元数据超时分别注入。模型停机时证据接口返回 200。Windows 的连接失败在一秒预算内以超时结束，已监听但故意阻塞的元数据请求约 1.01 秒返回 503。移走证据或语料索引、破坏语料 SQLite 后证据接口均返回 503，恢复文件后回到 200。八个并发模型探测共用四次元数据请求。另用现有固定 Qwen3 的实际 Ollama 端点核对模型就绪。探测没有发起生成或增加 GPU 计时采样。[Windows 回执](../agent/p69-evidence/windows-readiness.json)

```powershell
python -m agent.readiness_probe --root <prepared-evidence> --output tmp/readiness.json
```

加 `--live-model` 可检查本机固定模型的实际元数据。提供旧检出时用 `--workdir <baseline-checkout> --baseline`复现旧行为。Linux Compose 流程另检查模型不可达、真实 Ollama 空模型目录及协议替身就绪，并随后恢复同一任务。
