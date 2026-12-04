# P08 持久化任务、取消与会话边界

本地任务使用 SQLite WAL。客户端凭独立生成的随机 bearer 访问任务，数据库仅保存凭据 SHA256。任务 ID、客户端请求 ID和会话秘密分别处理。所有读取、执行或取消先核对凭据对应的任务所有者。请求 ID 在会话内幂等，同 ID 不同参数会拒绝。

执行器在每一轮模型调用和每一个工具后保存结果、证据、预算、下一步与未执行请求。一个模型响应若包含多个工具，恢复能从余下的工具继续。SQLite 租约确保只有持有有效租约的执行器能提交任务状态。HTTP 服务使用 12 秒租约，任务运行时每 2 秒续约，重启后按持久队列恢复已到期的任务。独立的 `agent.tasks run` 命令仍用 180 秒租约。任务墙钟预算包含中断等待。只有原子保存后的步骤保证复用，崩溃前未保存的只读调用或模型请求可能重新执行。恢复事件记录复用的调用数。来源内容、索引、代码或本地模型信息变动后，原任务历史仍可查询，续跑需要匹配原环境。跨版本启动会先检查持久队列的来源签名。[升级前预检](../deploy/P97_QUEUE_UPGRADE_PREFLIGHT.md)

取消在节点边界生效。正在执行的一次模型或工具请求可能结束或超时，控制器收到取消后不再开始下一步骤。服务端是否停止生成由服务端决定。共享运行入口使用 Ollama 60 秒空闲保活，由 Ollama 管理卸载。P09 将提供 HTTP、SSE 和 MCP 接入。

## 实测

Windows 完整测试 29 项通过。故障测试在首个工具结果提交后让真实子进程以 73 退出，使用可控测试时钟令租约过期后以新进程状态恢复。只执行第二个工具，前一个结果没有重跑。工具超时作为失败保留。另测试取消并发、同会话幂等、跨会话读取/取消/恢复、来源变更和历史结果复用判断。模型和故障工具使用可控替身。

随后使用真实本地 Qwen3 32B 运行一个独立文档任务，固定源码 `0991a39ccd8f88e4ea8c1b4d551061b9f956d958`。CLI 创建、执行和查询正常，另一会话读取返回 not_found。任务成功调用一次工具并保存引用，相同任务再次执行复用终态结果。真实模型和故障替身不合并计算结果。[真实 CLI 轨迹](p08-live/trace.json)

## Windows 复现

按 [运行环境](RUNTIME.md) 准备本地模型和证据索引。任务 JSON 示例见 [配置](p08-live/spec.json)。令牌留在客户端环境变量。

```powershell
$env:PROFILER_SESSION_TOKEN = (.venv\Scripts\python.exe -m agent.tasks --store tmp/tasks.sqlite new-session | ConvertFrom-Json).token
$task = (.venv\Scripts\python.exe -m agent.tasks --store tmp/tasks.sqlite create --spec agent/p08-live/spec.json --request-id docs-first | ConvertFrom-Json).task_id
.venv\Scripts\python.exe -m agent.tasks --store tmp/tasks.sqlite run $task --root tmp/evidence --db tmp/evidence.sqlite --corpus tmp/corpus.sqlite
.venv\Scripts\python.exe -m agent.tasks --store tmp/tasks.sqlite inspect $task
.venv\Scripts\python.exe -m unittest discover -s agent/tests
```
