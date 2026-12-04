# 同机共享任务库与独立 API 网关

同一台主机上的 API 可分成一个调度进程和多个网关。网关使用 `--gateway-only`，沿用任务注册、会话授权、持久入队、取消、状态、SSE 和只读证据入口。每个本地任务库由一个调度进程占用进程锁。第二个调度进程会在启动时退出，操作系统在原进程退出后释放锁。

用相同的任务库、证据、模型端口和队列限制在两个终端启动，并指定不同 API 端口。例如证据已经放在 `tmp/release-data` 时，从仓库根执行前两行和后两行。

```bash
python -m agent.service --port 8765 --store tmp/shared-tasks.sqlite \
  --root tmp/release-data --db tmp/release-data/evidence.sqlite --corpus tmp/release-data/corpus.sqlite
python -m agent.service --port 8766 --gateway-only --store tmp/shared-tasks.sqlite \
  --root tmp/release-data --db tmp/release-data/evidence.sqlite --corpus tmp/release-data/corpus.sqlite
```

网关的 `/ready` 检查本地任务库和证据。调度进程停机时，网关仍可保存待调度任务，调度进程恢复后按持久队列执行。监控调度需另外检查调度进程。两个端口使用同一份会话和任务记录，仍需分别校验所有者。进程级 HTTP 限流和 SSE 槽位各自统计，持久队列容量共用。此模式使用同一操作系统实例的本地磁盘。

## 双进程对照

用按会话轮转的队列预先排入两个会话的任务。旧版两个完整服务进程共用任务库，模型替身同时收到两条生成请求。候选版用调度进程加网关，峰值为一条。网关可从中断前的游标取得另一进程写入的事件，事件数量和最终游标与服务端终态相符。调度进程退出期间收到的第三个任务，重启后完成。另验证了异会话请求返回 404、网关拒绝即时派发，以及第二个调度进程启动返回退出码 2。[双进程回执](../agent/p104-evidence/shared-store-gateway.json)

三个候选任务均从登记的历史 Trace 得到 639 个 kernel 事件。对照使用真实 HTTP 服务和回环模型替身，覆盖同主机跨进程的 API 与调度边界，GPU 采样增量为 0。

```bash
python agent/p104-evidence/probe.py --root tmp/release-data --output tmp/shared-store-gateway.json
```
