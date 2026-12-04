# 主网关 SSE 配额满时续读

持久客户端收到主网关的会话 SSE 配额或进程 SSE 配额拒绝后，可从共用原任务库的备用网关续读。两个网关分别遵守各自的 `Retry-After`，切换时重新核对任务库标识。遇到请求速率或任务库争用时，客户端继续按原端点的响应退避。

实测先保存任务登记和派发的两条事件，再让调度进程完成同一个任务。在主网关打开占位订阅，确认它在整个对照期间仍能返回健康状态，同时持续拒绝新订阅。单端口模式和旧版备用模式均在预算内退出待续。新版备用模式沿用原任务 ID 和游标，客户端与服务端的事件序列逐条一致。

| 主网关限制 | 实际 HTTP 响应 | 旧版收到事件 | 新版收到事件 | 派发次数 |
| --- | --- | ---: | ---: | ---: |
| 单会话 1 条订阅 | 429 `session_stream_full` | 2/9 | 9/9 | 1 |
| 单进程 16 条订阅 | 503 `stream_full` | 2/9 | 9/9 | 1 |

Windows 与 WSL 的对照汇总逐字节一致。上述两组使用真实登记 Trace 和只读工具，未调用模型。另用固定 Qwen3 32B 复测单会话限制，7 条事件全部到账。任务库中的模型指纹与已登记配置一致。一次模型生成引用原 Trace 的 639 个 kernel 事件，离线回放核对通过。本轮新增 GPU 性能采样为 0。[修改前](../agent/p123-evidence/before.json) · [修改后](../agent/p123-evidence/after.json) · [固定模型回执](../agent/p123-evidence/live-receipt.json)

主、备端口和持久日志的配置沿用[双网关说明](P118_GATEWAY_FAILOVER.md)。使用同一份登记证据库可复跑两种配额。当本地已有固定模型时，可指定该模型的回环端口重跑单会话模型组。

```powershell
python agent/p123-evidence/probe.py --root tmp/release-data --output tmp/gateway-stream-failover.json --require-failover
python agent/p123-evidence/probe.py --root tmp/release-data --output tmp/gateway-stream-live.json --raw-output tmp/gateway-stream-live-receipt.json --live-model-port 11434 --require-failover
```
