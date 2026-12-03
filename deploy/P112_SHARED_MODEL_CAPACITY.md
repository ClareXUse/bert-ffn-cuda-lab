# 两个服务实例共享一个生成槽

两个服务进程各用自己的 HTTP 端口和 SQLite 任务库。共用容量为一的模型端点时，两个调度器可以通过同一个 `--model-slot-file` 协调模型派发。等待任务留在原队列，可以继续查询和订阅事件。已知的只读取证可通过独立证据槽完成。

| 两个实际 HTTP 进程与同一模型协议替身 | 未启用共享槽 | 启用共享槽 |
| --- | ---: | ---: |
| 首次生成保持运行期间，同时进入模型端点的生成请求峰值 | 2 | 1 |
| 另一实例的立即派发请求 | HTTP 202 | HTTP 503，附 `Retry-After: 1` |
| 生成仍在执行时，只读取证任务 | 完成 | 完成 |
| 两个正常模型任务最终返回核验答案 | 2/2 | 2/2 |

在共享槽启用的对照中，第二个模型任务排队时没有启动记录。另一个任务的排队期限设为 0.8 秒，Windows 回执中它在入队约 1.06 秒后以 `queue_wait_timeout` 结束，未提交生成。终止单独的持锁进程后，等待任务使用原任务 ID 恢复派发，只有一次启动和一次生成调用。Windows 与 WSL 的结论记录逐字节一致。[上版对照](../agent/p112-evidence/before.json) · [上版原始回执](../agent/p112-evidence/before-receipts.json) · [候选对照](../agent/p112-evidence/after.json) · [候选原始回执](../agent/p112-evidence/windows-receipts.json)

共享槽以同一主机的本地文件锁为协调点。让参与同一容量组的调度进程使用同一个稳定路径；各进程保留各自的队列与顺序。以下两条命令分别在两个终端从同一仓库根运行。先按复现入口准备 `tmp/release-data`。[环境和证据准备](../deliveries/profiler-agent/REPRODUCE.md#准备证据与环境)

```powershell
python -m agent.service --port 8765 --store tmp/instance-a.sqlite --root tmp/release-data --db tmp/release-data/evidence.sqlite --corpus tmp/release-data/corpus.sqlite --model-port 11434 --model-slot-file tmp/shared-model.lock --separate-evidence-worker
python -m agent.service --port 8766 --store tmp/instance-b.sqlite --root tmp/release-data --db tmp/release-data/evidence.sqlite --corpus tmp/release-data/corpus.sqlite --model-port 11434 --model-slot-file tmp/shared-model.lock --separate-evidence-worker
```

本轮验证的是两个进程的派发上限和队列行为。测量使用本地协议替身，未增加 GPU 采样。实际多设备容量仍待测量。

```powershell
python agent/p112-evidence/probe.py --root tmp/release-data --output tmp/model-capacity.json --raw-output tmp/model-capacity-receipts.json
```
