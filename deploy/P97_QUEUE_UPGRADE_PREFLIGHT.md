# 升级前核对持久任务队列

在候选环境运行 `agent.queue_preflight` 可以只读检查旧任务库。报告分别统计自动调度队列和需手动恢复的任务，以及各自未绑定、来源匹配或来源不匹配的数量。HTTP 服务默认在启动调度前检查持久队列。已有自动调度任务的来源绑定与候选环境不符时，启动返回退出码 3，保留队列和检查点。

在部署时先停止旧调度器，再用目标索引和证据目录运行预检。使用 `--check-model` 时，会核对来源匹配且已绑定的模型元数据。服务启动只核对来源，模型准入仍由任务的执行和重试逻辑负责。预检结果是对检查时状态的观察，任务重跑仍受剩余预算和租约约束。

```powershell
python -m agent.queue_preflight --store tmp/release-tasks.sqlite --root tmp/release-data --db tmp/release-data/evidence.sqlite --corpus tmp/release-data/corpus.sqlite --check-model
```

跨版本演练从固定的 P95 提交启动旧服务，等已登记的 Trace 写入检查点后结束旧进程。候选版使用同一份证据和临时任务库验证启动保护，再在任务库副本上重现原接管行为。Windows 和 WSL 的结构化结果逐字节一致。

| 操作 | 观察结果 |
| --- | --- |
| 候选版默认启动 | 退出码 3，队列、检查点、模型绑定及历史事件保持原样 |
| 候选版按原接管行为处理任务库副本 | 任务进入 `failed/source_changed`，队列条目被移除 |
| 用原任务库重启旧提交 | 原任务完成，复用一次保存的 Trace 调用，答复为 639 个 kernel 事件 |

演练的模型响应来自回环协议替身。使用 `--allow-incompatible-queue` 会采用原接管行为，已绑定到其他来源的任务可能在派发时以 `source_changed` 结束。[双平台演练回执](../agent/p97-evidence/upgrade.json)

```powershell
python -m agent.queue_upgrade_probe --root tmp/release-data --output tmp/queue-upgrade.json
```
