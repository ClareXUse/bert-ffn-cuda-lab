# 双会话共享持久队列的接纳上限

双会话突发对照中，旧版允许第一个会话占用全部 16 个持久队列条目，第二会话随后收到全局队列已满的 503。P40 增加可配置的单会话容量。SQLite 在同一写事务内核对全局容量与会话已持有的条目，再登记入队。达到本会话的限额时返回 `429 session_queue_full` 和 `Retry-After: 1`。`503 queue_full` 继续表示全局容量用尽。

实测先用一个模型协议替身阻塞会话 A 的首个请求，再让 A 尝试提交 15 个请求。随后 A 和 B 各并发提交一个请求。新版配置每会话上限为 8，包含从持久队列开始执行但尚未结束的任务。

| 环境 | A 的突发请求获准入队 | 并发追加的 A 请求 | 并发提交的 B 请求 |
| --- | ---: | ---: | ---: |
| Windows 旧版 | 15/15 | 503 | 503 |
| Windows P40 | 7/15 | 429 | 202 |
| WSL P40 | 7/15 | 429 | 202 |

两端均确认重复提交已入队任务不占用新条目，取消后可重新接纳，同一队列中获准的请求按 FIFO 开始执行。跨会话读取均为 404。单独打开同一 SQLite 的四个连接并发提交，测试确认同会话上限在竞争下仍有效。[Windows 旧版](p40-evidence/windows-baseline.json) · [Windows P40](p40-evidence/windows-candidate.json) · [WSL P40](p40-evidence/wsl-candidate.json)

Windows 上使用真实 Qwen3 32B，把上限设为每会话 1 个条目，通过两个会话并发提交两条注册 Trace 请求。两条均获 202，执行顺序与入队事件一致，两次模型生成和两次工具调用均完成，事件数和 CUDA 时长分别通过其证据检查。Windows 与 WSL 各通过 157 项测试。接纳上限作用于会话标识，实测范围为单模型槽和两个会话。[真实模型回执](p40-evidence/windows-live.json) · [复核记录](p40-evidence/verification.json)

本地开启使用 `--session-queue-limit 8`，Compose 使用 `PROFILER_SESSION_QUEUE_LIMIT=8`。默认值 0 配合 16 个全局条目使用。Compose 检查单独启用上限 1，通过服务 API 验证同会话收 429、第二会话收 202，以及两个请求仍按 FIFO 完成。[可复现部署](README.md)

```powershell
python -m agent.session_queue_probe --workdir . --root tmp/release-data --db tmp/release-data/evidence.sqlite --corpus tmp/release-data/corpus.sqlite --output tmp/p40-session-burst.json
```

按[交付入口](../deliveries/profiler-agent/REPRODUCE.md)准备证据目录。旧版对照可把 `--workdir` 指向旧版仓库根，并添加 `--baseline`。
