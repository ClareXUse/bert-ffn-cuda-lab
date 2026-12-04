# 任务库短暂离线后的恢复

运行时使用 SQLite 的 `mode=rw` 打开已有任务库，避免路径短暂不可访问时生成同名空库。任务接口对存储故障返回可重试的 503，调度循环继续检查持久队列。调度因其他异常意外结束时，就绪接口会报告停止。[SQLite URI 打开模式](https://www.sqlite.org/uri.html)

Windows 和 WSL 各使用独立任务库运行同一回环 HTTP 探测。先为受控诊断任务登记正在使用的租约和调度请求，再暂时移走任务库文件。恢复原文件期间保持同一个服务进程和客户端游标。两端的修正前回执、修正后回执分别逐字节一致。

| 检查 | 修正前 | 修正后 |
| --- | --- | --- |
| 原库不可访问时查询任务 | HTTP 500 | HTTP 503，`store_unavailable`，`Retry-After: 1` |
| 服务在原路径生成同名空库 | 是 | 否 |
| 原库放回后 `/ready` | HTTP 200 | HTTP 200 |
| 原任务后续状态 | 租约到期后仍为 `running`，无新增事件 | 自动接管并以 `partial_answer` 结束 |

修正后的 SSE 从故障前游标收到 5 个事件，包含一次 `resumed`、一次工具调用和一次 `finished`。引用离线重放通过。场景在租约持有者首次取证前模拟中断，恢复后用已登记的 Trace 完成部分应答，模型 token 为零。另从探测用任务库移除队列依赖表，确认调度停止后 `/ready` 返回 503 和 `dispatcher_stopped`。[修正前回执](../agent/p92-evidence/before.json) · [修正后回执](../agent/p92-evidence/after.json)

在仓库根目录使用已准备的证据工作区运行。命令使用临时任务库和保留的回环端口。

```powershell
python agent/p92-evidence/probe.py --root tmp/release-data --output tmp/store-reappearance.json
```
