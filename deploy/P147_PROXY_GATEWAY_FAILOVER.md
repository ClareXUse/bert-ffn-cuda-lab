# 代理返回 HTTP 错误时的备用网关

持久客户端在接收到网关的非 JSON HTTP 502、503 或 504 后，可以从已经配置的备用端口继续任务。日志必须已绑定任务库，切换后要再次核对该库身份。故障端口仍按自己的 `Retry-After` 退避。任务库争用、请求限流等应用响应沿用现有退避，SSE 配额满时仍可切换。

实测先让 CLI 登记任务、请求派发并保存两条事件，再启动调度进程。主网关前的本地代理对指定路由持续返回故障页，其他路由照常转发。重连预算为 3 秒，故障端口的 `Retry-After` 为 8 秒。

| 受影响路由 | 故障 | 旧版日志 | 新版日志 |
| --- | --- | ---: | ---: |
| 任务状态 | HTTP 503 | 2/9，待续读 | 9/9，取得结果 |
| SSE 事件流 | HTTP 502 | 2/9，待续读 | 9/9，取得结果 |

两条对照的数据库均只登记和派发一次。候选结果与服务端事件逐条一致，终态的 Trace 引用离线重放通过。Windows 和 WSL 的对照摘要逐字节一致。单元测试还覆盖 HTTP 504、两个端口都需退避、绑定前主网关不可用和备用端口指向另一任务库。演练复用了历史 Trace，模型调用和新增 GPU 采样均为 0。[旧版回执](../agent/p147-evidence/before.json) · [新版回执](../agent/p147-evidence/after.json)

使用[双网关配置](P118_GATEWAY_FAILOVER.md)运行持久客户端。已准备登记证据库时，可重跑代理故障演练。

```powershell
python agent/p147-evidence/probe.py --root tmp/release-data --output tmp/proxy-gateway-failover.json --require-failover
```
