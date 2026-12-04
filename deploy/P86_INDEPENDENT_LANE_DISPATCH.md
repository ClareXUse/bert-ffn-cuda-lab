# 证据任务执行期间的 FIFO 派发

启用独立证据槽时，旧版 FIFO 只读取队首。若队首正在证据槽执行，服务会在模型槽已经空闲时继续等待。真实 Qwen3 32B 配对试验中，后续请求在旧版约 4.25 秒时因排队超时结束，候选版在约 0.28 秒时启动并正确返回登记的 kernel 事件数。[原始任务、工具和事件回执](../agent/p86-evidence/receipts/) · [逐项复算](../agent/p86-evidence/replay-summary.json)

每次通过 HTTP 提交三个任务。首个模型任务产生响应后由试验程序短暂停住，直到证据槽取得登记 Trace 的查询资格。此时提交第二个模型任务，给它 4 秒排队上限，随后放行首个任务。证据槽保持暂停，直至第二个模型任务启动或超时。通过 SQLite 持久事件 ID 核对先后关系，排队时间取入队事件到启动或超时事件的时间差。

| Windows 条件 | 旧版 | 候选版 |
| --- | ---: | ---: |
| FIFO，真实 Qwen3 32B | 4.249 秒，超时 | 0.280 秒，启动 |
| FIFO，回环模型替身 | 4.270 秒，超时 | 0.299 秒，启动 |
| 会话轮转，回环模型替身 | 0.279 秒，启动 | 0.272 秒，启动 |

候选版在选取 FIFO 队首前跳过本进程已经占用证据槽的任务。首个模型任务结束后，第二个模型任务在证据槽释放前启动。证据任务仍保存了相应 Trace 的 SM 占用率缺证回执，未调用模型。每轮跨会话读取返回 404。每个条件运行一次，数据用于验证此次调度机制。[本机与 WSL 回执](../agent/p86-evidence/receipts/)

首次 WSL 试验从 Windows 挂载路径读取证据，第二个任务到达排队期限时，首个模型任务仍未写入终态。这次试验未形成模型槽空闲的对照条件。将同一份代码和证据复制到 WSL 本地文件系统后，FIFO 对照通过。[跨盘运行回执](../agent/p86-evidence/wsl-mounted-attempt.json)

发布预检继续使用 126 道公开开发题，证据快照更新了任务库实现指纹。已有不同实现指纹的任务，可用原版本服务完成，再切换候选版本。独立命题资料包已按新配置重新生成。[发布配置](../agent/p86-evidence/evaluation-config.json) · [命题资料包](../agent/p86-evidence/holdout-authoring.zip)

## 复现

在仓库根安装服务依赖，并按[交付说明](../deliveries/profiler-agent/REPRODUCE.md)准备证据。用两条命令验证候选版 FIFO。运行真实模型时给第一条加 `--real-model`，并确保回环 Ollama 提供固定的 Qwen3 32B。

```powershell
python agent/p86-evidence/probe.py --root tmp/release-data --output lane-dispatch.json --expect parallel
python agent/p86-evidence/replay.py --output lane-dispatch-replay.json
```

[文件及哈希](../agent/p86-evidence/artifact-manifest.json)
