# 模型故障期间的取证与任务恢复

旧版在任务启动时校验 Ollama。模型端口拒绝连接时，两个受测请求均留在队列，未执行 Trace 查询。新版在首次生成前校验模型，已经能由证据得出结论的任务可以完成。需要模型生成的任务保留已核验的工具回执，并把 `model_unavailable` 和 `retryable: true` 写入任务结果。

在同一 Windows 主机上，用单独的本地 Agent 服务、临时 SQLite 任务库和一个拒绝连接的回环端口演练。故障注入只影响该服务的 Ollama 连接。恢复时重启 Agent 进程，接回实际运行于 RTX 3090 的固定 Qwen3 32B，再用原任务 ID 续跑。

| 检查 | 旧版（1 轮） | 新版（3 轮） |
| --- | ---: | ---: |
| 模型离线时，缺证请求保存带字段和 Trace 哈希的拒答 | 0/1 | 3/3 |
| 需要模型的任务先完成取证，再保存可重试原因 | 0/1 | 3/3 |
| 服务重启且模型恢复后，原任务成功完成 | 1/1 | 3/3 |
| 恢复期间执行 Trace 查询的次数 | 1 | 0 |
| 再次离线时复用已保存的拒答 | 未测 | 3/3 |

首次生成前将已核验的模型环境指纹绑定到任务。再次生成时，模型环境变化会阻止使用旧检查点。已完成的模型答复仍可按权限读取，显式复用会重新校验该环境。任务恰好被另一个进程完成时，复用也须经过同一校验。证据摘要、运行数据、代码和任务总预算的现有检查继续生效。[故障审计](p27-evidence/outage/audit.json) · [HTTP 与 SSE 原始记录](p27-evidence/outage/)

模型健康时，60 秒的到达负载共向真实 FIFO 服务提交 16 个请求，覆盖单源文档、Trace、联合证据与明确拒答。16 个请求全部完成并通过确定性门槛，FIFO 顺序、SSE 完成事件和跨会话读取边界通过复算。[正常负载记录](p27-evidence/mixed/)

这轮验证覆盖 Agent 服务已启动后的连接故障。恢复使用原任务的剩余总预算。三轮故障演练和一轮正常负载都使用单个模型槽，独立留出、人工语义复核与多设备容量仍待验收。

## 复现

Windows 和 WSL 各通过 128 项回归，两侧分别复算故障回执和正常负载，得到相同的审计文件。[发布文件清单](p27-evidence/artifact-manifest.json)

按[部署复现入口](../deliveries/profiler-agent/REPRODUCE.md)准备证据与固定模型。在版本对照时，从 P26 创建保存旧实现的 worktree。探针使用临时文件和端口，在演练结束后关闭测试服务。

```powershell
& $py -m agent.model_outage_probe --workdir <P26-worktree> --root tmp/release-data --db tmp/release-data/evidence.sqlite --corpus tmp/release-data/corpus.sqlite --output tmp/model-outage-baseline.json --baseline
& $py -m agent.model_outage_probe --workdir . --root tmp/release-data --db tmp/release-data/evidence.sqlite --corpus tmp/release-data/corpus.sqlite --output tmp/model-outage-candidate.json
& $py -m agent.audit_model_outage --baseline tmp/model-outage-baseline.json --candidate tmp/model-outage-candidate.json --output tmp/model-outage-audit.json
```

正常负载使用 `agent.soak_model_service --fifo --seconds 60 --interval 5 --burst-every 4`。按[题集说明](EVAL_SPLIT.md)准备 84 道公开开发题，使用 [负载汇总](p27-evidence/mixed/summary.json) 中的顺序选择五个 `--case`。用 `agent.audit_service_soak` 复算封存的答复、事件和请求顺序。
