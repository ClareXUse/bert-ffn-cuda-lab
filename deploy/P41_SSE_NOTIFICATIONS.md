# SSE 提交后通知与断线续读

旧服务每条 SSE 连接每隔 0.2 秒读取 SQLite。多个客户端订阅同一任务时，空闲读取会随连接数增加。P41 在同一服务进程提交任务事件后唤醒对应订阅。订阅按事件 ID 从 SQLite 继续取页，每秒回读一次来发现其他进程的提交。唤醒信号只发生在事务提交后。读者仍按持久化的事件 ID 顺序回放。

实测为一个本机服务进程、8 个客户端订阅同一任务。在所有客户端读到初始事件后，记录 2.25 秒安静窗口内该任务的成功事件页读取数。随后取消任务，验证每条连接收到相同的三个事件。另一客户端在初始事件后断开，任务取消后持原 `Last-Event-ID` 重连，恰好补齐两个后续事件。

| 平台 | 旧版空闲读取 | P41 空闲读取 | 新版 8 条流收到取消事件 |
| --- | ---: | ---: | ---: |
| Windows | 81 | 17 | 8/8 |
| WSL | 88 | 16 | 8/8 |

四轮中健康检查和第二会话的任务查询都返回 200，第二会话读取原任务返回 404。回归测试还覆盖事务回滚不产生通知、另一 SQLite 连接提交后由周期回读获取事件，以及游标重连去重。Windows 和 WSL 各通过 159 项测试。[Windows 旧版](p41-evidence/windows-baseline.json) · [Windows 最新版](p41-evidence/windows-candidate.json) · [WSL 旧版](p41-evidence/wsl-baseline.json) · [WSL 最新版](p41-evidence/wsl-candidate.json)

Windows 另起一个实际服务，用真实 Qwen3 32B 运行登记 Trace 题。客户端先建立订阅，再提交任务。订阅收到工具、检查点及完成等 7 个事件，按最后的检查点游标重连后得到完成记录。查询结果通过 kernel 事件数证据检查。[真实模型 SSE 回执](p41-evidence/windows-live.json) · [复算记录](p41-evidence/verification.json)

上述读取计数覆盖空闲窗口中的事件页读取，控制组与新版均使用本机回环和临时任务库。

```powershell
python -m agent.sse_notification_probe --workdir . --output tmp/p41-sse.json
```

测试依赖使用[交付入口](../deliveries/profiler-agent/REPRODUCE.md)中的服务环境。旧版对照在 `--workdir` 指向的历史工作树运行，添加 `--baseline`。
