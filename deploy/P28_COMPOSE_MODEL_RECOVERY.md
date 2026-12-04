# Compose 冷启动与模型端点恢复

证据服务可以在 Ollama 不健康时冷启动，读取已登记的 Trace，并完成能直接由证据判定的任务。需要生成的请求会保存已取得的回执和可重试原因。旧配置把 Ollama 的 `service_healthy` 设为启动前提。新配置允许先启动数据库和证据服务，再单独启动 Ollama。[Docker Compose 启动顺序](https://docs.docker.com/compose/how-tos/startup-order/)

Linux GitHub Actions 使用 Docker Compose 5.1.3 运行以下检查。对照只恢复旧的启动依赖，令同一 Ollama 镜像的容器保持不健康且端口拒绝连接。移除这项依赖后，证据服务启动，Ollama 容器仍处于不健康状态。

| 阶段 | 实测结果 |
| --- | --- |
| 恢复旧启动依赖 | 启动命令返回非零，证据服务未启动 |
| 新配置冷启动 | `/health` 返回成功，pgvector 为 0.8.7，已登记 Trace 查询返回 639 条 Kernel 事件及 3 个已核验摘要文件 |
| Ollama 端口不可用 | 缺失 SM 占用率的请求保存拒答，包含运行 ID 和原始 Trace 哈希。需要模型的另一任务保留一条工具回执，返回 `model_unavailable` |
| 启动真实空模型 Ollama 0.23.0 | 端点健康，模型清单为空。同一任务返回 `model_not_installed`，原回执保留 |
| 使用隔离协议替身续跑 | 同一任务完成，两次续跑均使用已保存回执。合计一次 Trace 查询、一次替身生成调用。证据服务容器全程保持运行 |

未认证 MCP 请求返回 401，跨会话读取返回 404。发布证据保存了工具结果、任务结果和 SSE 事件。[CI 实测](https://github.com/ClareXUse/bert-ffn-cuda-lab/actions/runs/46917609158) · [原始回执](p28-evidence/recovery-receipts.json) · [来源与哈希](p28-evidence/artifact-origin.json)

真实 Ollama 容器验证到端点恢复和模型清单检查。最终生成由协议替身验证，RTX 3090 上的真实 Qwen3 恢复沿用 P27 的独立本机演练。此次覆盖 Linux Compose 冷启动和单模型任务恢复。独立留出评测、人工语义复核和多设备容量仍待验收。[真实模型演练](../agent/P27_MODEL_OUTAGE.md)

## 复现

用[部署说明](README.md)中的分步命令启动服务。完整故障演练由 [GitHub Actions](../.github/workflows/profiler.yml) 使用专用 Compose 项目执行。它从已发布的迹线摘要构建只读夹具，校验三份输入的大小和 SHA-256，并仅在测试项目内启动、替换和清理容器。Windows 和 WSL 各通过 129 项回归，本地核对了夹具和回执，实际容器演练在 Linux CI 运行。文件清单以 Git 发布的文件字节为准。[探针](compose_recovery_smoke.py) · [发布文件清单](p28-evidence/artifact-manifest.json)
