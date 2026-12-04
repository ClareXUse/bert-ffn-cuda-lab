# 持久客户端的备用网关

两个网关共享同一个 SQLite 文件时，客户端可在主连接中断后切换到备用端口，沿用原会话、任务 ID 和最后写入的 SSE 游标。客户端首次连到主网关时保存当前会话与本地数据库文件的标识。切换前核对备用端口，后续请求也携带该标识。误指向另一份数据库时，客户端在登记或派发前停止。复制了相同会话、任务和数据的库也会被拦下。

在隔离的回环环境中，让主、备网关和调度进程共用一个任务库。客户端保存前两条事件后终止主网关，再由调度进程完成任务。单端口与备用端口对照使用相同的模型协议替身。下表的游标来自各自的持久日志和服务器 SSE。

| 指标 | 单端口客户端 | 配置备用端口 |
| --- | ---: | ---: |
| 客户端中断前游标 | 2 | 2 |
| 客户端退出时游标 | 2 | 7 |
| 服务端最终游标 | 7 | 7 |
| 登记任务及派发次数 | 各 1 | 各 1 |
| 客户端退出码 | 3，仍待续读 | 0，取得核验答复 |

固定 Qwen3 32B 的额外实测同样续读到游标 7。客户端与服务端的任务和事件逐条一致，单次模型生成返回登记 Trace 的 639 个 kernel 事件。Windows 与 WSL 的替身对照摘要一致。回归另覆盖主网关登记已提交、响应丢失时的幂等重试，以及客户端尚未确认主任务库时拒绝向备用端口提交。本轮实测覆盖单主机 API 网关故障，新 GPU 采样为 0。[单端口回执](../agent/p118-evidence/single-origin-receipt.json) · [备用端口回执](../agent/p118-evidence/failover-receipt.json) · [固定模型回执](../agent/p118-evidence/live-qwen-receipt.json)

按照[共享任务库部署](P104_SHARED_STORE_GATEWAY.md)启动调度进程和网关，保证主、备网关指向同一个本地 SQLite 文件。首次创建日志时保持主端口可达，客户端会先固定该文件的身份。示例假定主网关监听 8765、备用网关监听 8766，且环境变量 `PROFILER_SESSION_TOKEN` 已包含会话令牌。迁移到另一份文件时，原日志仍绑定原文件。请按备份恢复流程核对任务 ID 和游标，再经 API 续读。[备份恢复](P56_TASK_BACKUP.md)

```powershell
python -m agent.task_client --port 8765 --fallback-port 8766 --journal tmp/graph-task.sqlite --question "How does cudaGraphLaunch reduce host overhead?"
python -m agent.task_client --port 8765 --fallback-port 8766 --journal tmp/graph-task.sqlite
python agent/p118-evidence/probe.py --root tmp/release-data --output tmp/gateway-failover.json
```
