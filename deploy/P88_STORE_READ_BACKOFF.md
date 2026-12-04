# 任务库短暂锁定时的查询与续读

另一个进程独占锁住 SQLite 任务库时，旧版任务查询返回 HTTP 500，已打开的事件流也出现传输中断。修复后，普通查询返回可重试的 `503 store_busy`。已经开始发送的事件流会发出 `retry: 1000`，随后正常结束。客户端保留最后收到的事件 ID 即可续读。[实测回执](../agent/p88-evidence/)

| 检查项 | 旧版 | 候选版 |
| --- | --- | --- |
| 锁定期间查询任务 | HTTP 500，无重试提示 | HTTP 503，`store_busy`，`Retry-After: 1` |
| 已打开的 SSE 流 | HTTP 传输中断 | 发出一秒重连提示，正常结束 |
| 释放锁后按原游标续读 | 两条后续事件 | 两条后续事件，ID 顺序一致 |
| 存活检查及会话隔离 | `/health` 返回 200，跨会话任务返回 404 | `/health` 返回 200，跨会话任务返回 404 |

Windows 和 WSL 分别用两个独立进程完成前后对照。先通过真实 HTTP 建立事件流并收到 `created`，再由另一个进程取得独占锁。锁定期间用额外 SQLite 连接确认任务库确实拒绝读取。释放锁后取消原任务，用原游标读取 `cancel_requested` 和 `cancelled`。两平台的前后回执分别一致。该对照覆盖任务库争用期间的 HTTP 行为与 SSE 续读。[Windows 修改前](../agent/p88-evidence/windows-before.json) · [Windows 修改后](../agent/p88-evidence/windows-after.json) · [WSL 修改前](../agent/p88-evidence/wsl-before.json) · [WSL 修改后](../agent/p88-evidence/wsl-after.json)

候选版统一处理已识别的 SQLite 读锁争用。SSE 的重连提示不带任务事件 ID，服务端没有因此增加事件记录。原任务、事件 ID 和会话访问边界在恢复时按持久化记录核验。[HTTP 与 SSE 使用说明](../agent/P09_SERVICE.md)

## 复现

按[交付说明](../deliveries/profiler-agent/REPRODUCE.md)准备证据和服务环境。探测程序会启动回环服务，使用临时任务库。发布预检从 126 道公开题和本版固定配置生成独立命题资料包。[固定配置](../agent/p88-evidence/evaluation-config.json) · [命题包](../agent/p88-evidence/holdout-authoring.zip)

```bash
python agent/p88-evidence/probe.py --root tmp/release-data --output store-read-backoff.json --expect backoff
```

[文件及哈希](../agent/p88-evidence/artifact-manifest.json)
