# 持久队列的跨进程追踪

同机 API 网关接受任务后，另一个进程可以从 SQLite 队列执行。旧版执行记录在首次运行和重启后各自开始新的 trace，值班人员需要手动拼接请求和失败原因。候选版在首次入队事务中保存服务生成的 W3C `traceparent`，后台执行据此关联请求。重复入队沿用原关联，完成或取消后随队列记录删除。原有无上下文的队列记录仍可派发。[W3C Trace Context](https://www.w3.org/TR/trace-context/#traceparent-header)

用固定的历史 Trace 和回环模型协议替身运行相同对照。网关先入队，再独立启动执行进程。第一次模型准入模拟模型缺失，保存已取得的 Trace 证据。关闭执行进程，恢复替身，再启动执行进程并接纳另一会话的任务。两个任务均引用登记 Trace 的 639 个 kernel 事件。故障任务重试复用了已保存的工具回执。

| 核对项 | 上一候选 | 本轮候选 |
| --- | ---: | ---: |
| 后台执行可从原入队请求追踪 | 0/3 | 3/3 |
| 获得已核验答案的任务 | 2/2 | 2/2 |
| 会话间读取对方任务 | HTTP 404 | HTTP 404 |

三次执行包括故障前一次、执行进程重启后重试一次，以及另一会话的一次正常执行。跨会话 trace 独立，重复入队保持同一父 span。测试还核对模型和工具 span 的祖先路径、忽略客户端传来的 `traceparent` 和 `baggage`、以及追踪文件中没有令牌和问题原文。使用两个网关进程、两个执行进程和两次替身生成，GPU 新采样为 0。[上版原始 span](../agent/p117-evidence/windows-before-spans.json) · [候选原始 span](../agent/p117-evidence/windows-after-spans.json) · [候选汇总](../agent/p117-evidence/after.json)

在[同机共享任务库](P104_SHARED_STORE_GATEWAY.md)的网关和执行进程上分别设置 `--telemetry-file`。从执行文件用 `task.id` 查到 `agent.task` 行，再用 `trace_id` 和 `parent_id` 在网关文件定位原入队请求。队列里已有的旧执行检查点遵循现有的升级预检和排空流程。[跨版本升级预检](P97_QUEUE_UPGRADE_PREFLIGHT.md) · [排空操作](P98_TASK_DRAIN.md)

```powershell
python agent/p117-evidence/probe.py --root tmp/release-data --expect linked --output tmp/queued-dispatch-tracing.json --raw-output tmp/queued-dispatch-spans.json
```
