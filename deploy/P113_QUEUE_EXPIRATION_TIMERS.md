# 共享生成槽下的排队期限

调度器从 SQLite 读取最近的到期时间，按该时间或队列通知唤醒。模型重试的总预算用尽时，如果任务仍有有效执行租约，要等租约结束才能将其终止。0.5 秒的兜底轮询用于发现其他进程写入的任务以及共享模型槽的释放。

实测使用两个实际 HTTP 服务、两份任务库及一个本地模型协议替身。第一个服务保持生成槽占用，第二个服务分三批登记 18 个短期限任务，等待上限为 0.22 至 0.87 秒。超时延迟由 SSE 终态事件的服务端时间减去实际持久化的期限，未使用客户端接收时间。测试同时核对超时顺序、共享生成槽释放后的两项 FIFO 任务，以及持槽期间的只读取证。

| 环境 | 上版延迟中位数 / 最大值 | 候选延迟中位数 / 最大值 | 候选 200 ms 内结束 |
| --- | ---: | ---: | ---: |
| Windows | 263.0 / 442.7 ms | 18.4 / 31.6 ms | 18/18 |
| WSL | 216.7 / 406.9 ms | 2.4 / 3.6 ms | 18/18 |

两环境的交错期限均按截止时间顺序处理。生成槽仍被对端占用时，只读取证返回已核验的缺证答复。槽释放后，两项等待任务按原入队顺序执行，各生成一次。首次 WSL 探针发生普通会话限流，表中采用每任务开启一条 SSE 流的正式复跑结果。200 ms 是本机回归检查的阈值。本轮验证本机服务调度，未新增 GPU 采样。[Windows 上版](../agent/p113-evidence/windows-before-events.json) · [Windows 候选](../agent/p113-evidence/windows-after-events.json) · [WSL 上版](../agent/p113-evidence/wsl-before-events.json) · [WSL 候选](../agent/p113-evidence/wsl-after-events.json)

```powershell
python agent/p113-evidence/probe.py --root tmp/release-data --output tmp/queue-expiration-timing.json --raw-output tmp/queue-expiration-events.json
```
