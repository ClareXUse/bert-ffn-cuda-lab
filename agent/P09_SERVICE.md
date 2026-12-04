# P09 本地 HTTP、SSE 与 MCP 服务

服务将同一套七个只读证据工具提供给 HTTP 和 MCP 客户端。服务端固定资料根和索引，客户端输入经过相同工具校验。模型任务沿用 SQLite 任务状态和恢复检查点。创建任务后调用 resume 启动，未获调度的任务保留为 queued。

## 客户端验证

Windows 使用真实资料索引启动 Uvicorn，由另外的进程通过网络调用。MCP Python SDK 1.30.0 协商协议 2025-11-25，发现七个工具。两个传输返回相同的 PyTorch 2.7 文档引用及 P00 数值比较。P00 对照使用序列长 128、批量 1、FP16、正式预热 100 次的编码器配置，eager 与 CUDA Graph 各三个进程、每进程 200 条原有采样。逐进程 P50 的中位数分别为 2.720 ms 与 1.310 ms，相对变化以 eager 为分母。系统将模式准备差别保留为协议限制。本项重新读取和计算历史数据。

真实 Qwen3 32B 任务成功调用一次文档搜索。客户端接收 created 后断开，用 Last-Event-ID 续读 started、工具结果和 finished，无重复 ID。另一次验证取消了队列中任务。该文档题给出了目标章节，用于验证服务链路。HTTP 和 MCP 同样拒绝非法单位和未注册的穿越路径。服务测试另用故障注入覆盖注册记录中的越界路径、每会话限流、会话签发限流、后台并发上限、模型不可用事件和租约释放。完整记录在[验证目录](p09-live/)。

## 启动

按[数据工具说明](README.md)准备联合证据库、证据根及 PyTorch 2.7 文档库。模型任务需要本机 Ollama 和固定的 Qwen3 32B，见[本地模型配置](RUNTIME.md)。独立环境安装使用含哈希的锁文件。以下命令从仓库根执行。

```powershell
New-Item -ItemType Directory -Force tmp | Out-Null
py -3.10 -m venv tmp/profiler-service
$profilerPy = "tmp\profiler-service\Scripts\python.exe"
& $profilerPy -m pip install --require-hashes -r agent/service-requirements.lock
& $profilerPy -m agent.service --store tmp/service.sqlite --root tmp/evidence --db tmp/evidence.sqlite --corpus tmp/corpus.sqlite
```

Linux 可用 Python 3.12 建环境，并把解释器路径改为 tmp/profiler-service/bin/python。任务数据库的父目录需先创建。

## 调用

默认监听 127.0.0.1:8765，也可使用 IPv6 回环地址。OpenAPI 位于 /openapi.json。MCP 使用 Streamable HTTP，请求地址为 /mcp/，客户端为连接配置 Authorization Bearer。以下示例应在另一个终端运行。

运维可用 `GET /health` 检查进程存活，用 `GET /ready` 检查证据服务。需要模型的调用方可先查 `GET /ready/model`，其中包含登记模型的就绪状态。两种就绪接口在依赖检查失败时返回 503，业务请求仍按自身预算和会话调度。[就绪接口与故障复现](../deploy/P69_SERVICE_READINESS.md)

轮询任务时，`partial_answer` 是终态，SSE 最后发送 `finished`。在同一登记 Trace 请求中只得到部分指标时，`result.answer.claims` 与 `references` 给出核验过的部分，`refusal_evidence.missing_metrics` 指出缺少的指标。要求全部指标的客户端应检查终态和缺证字段。恢复请求可复用相同证据版本下的结果。[混合 Trace 请求](P47_PARTIAL_TRACE_ANSWER.md)

如果题面和请求参数的批次或文档版本冲突，或时钟与分位数的对应关系无法确定，服务在调用工具和模型前结束任务。终态保持 `insufficient_evidence`，`result.answer.clarification` 给出需要确认的字段。`cohort` 和 `document_version` 提示同时保留题面要求与请求参数值，`timing_clock` 提示保留待配对的时钟和分位数。按收敛后的范围提交新任务。公开诊断仅保留已核验的澄清类型。[端到端澄清回执](P141_SCOPE_CLARIFICATION.md)

比较多个明确版本的同一个登记文档事实时，清除单版本 `docs_version` 限制并提交新任务。运行 `python -m agent.prepare_demo --docs-via-curl --with-profiler-2-6 --output tmp/versioned-evidence` 可建立包含 PyTorch 2.6 与 2.7 Profiler 文档的独立证据目录。服务启动时将三个证据路径指向该目录。2.6 的补充内容只参与显式指定 2.6 的查询。[版本证据和复现](P144_PROFILER_DOCUMENT_RELEASES.md) `result.answer.document_coverage.versions` 逐项给出版本、核验状态及对应工具轨迹序号。题面允许逐版本给出结果时，`partial_answer` 只包含有引用的已核验版本。题面要求完整覆盖且存在缺证时，终态为 `insufficient_evidence`，回执仍可用于定位缺失版本。

诊断已登记的 RTX 3090 Windows Profiler 失败采集时，可用 `--with-profiler-2-5-1` 准备含对应版本源码的证据目录。`result.answer.profile_diagnosis` 指向采集记录与构建依据各自的工具轨迹。报告会分别给出实测事件数和官方构建条件，并说明已安装二进制的编译选项仍需另行核实。[采集与构建对照](P145_WINDOWS_CAPTURE_BUILD_EVIDENCE.md)

同时查询两个登记 Trace 的 kernel 事件数时，如果其中一个是已登记的 Windows 失败采集，`result.answer.capture_observation` 给出失败采集的计数与回执位置。可用的 Trace 指标仍绑定各自的运行，缺少的指标保留在 `refusal_evidence.trace_gaps`，此时终态为 `partial_answer`。[采集记录与 Trace 对照](P146_PAIRED_CAPTURE_OBSERVATION.md)

```powershell
$profilerUrl = "http://127.0.0.1:8765"
$session = Invoke-RestMethod -Method Post "$profilerUrl/v1/sessions"
$headers = @{Authorization = "Bearer " + $session.token}
$task = Invoke-RestMethod -Method Post "$profilerUrl/v1/tasks" -Headers $headers -ContentType "application/json" -Body '{"request_id":"graph-docs-01","spec":{"question":"How does cudaGraphLaunch reduce host overhead?","docs_version":"2.7","required_sources":["official_docs"]}}'
$taskUrl = "$profilerUrl/v1/tasks/$($task.task_id)"
Invoke-RestMethod -Method Post "$taskUrl/resume" -Headers $headers
Invoke-RestMethod "$taskUrl" -Headers $headers
```

状态查询含该会话任务结果。取消调用 POST /v1/tasks/{task_id}/cancel。任务所有者可通过 GET /v1/tasks/{task_id}/events 读取 SSE。连接最多维持约 30 秒，断线后以 Authorization 和 Last-Event-ID 请求下一批，或省略 Last-Event-ID 从头读取。SSE 的 tool 事件含工具名、尝试序号、状态和错误码。worker_error 表示执行准备或后台故障，查询状态后可对 queued 任务再次调用 resume。进程中断的任务仍按此前租约约定恢复。证据可用 POST /v1/tools/{name} 调用工具，或以 evidence_id 查询 GET /v1/evidence。

首次入队可加 `retry_model=true` 启用有限的模型准入重试。若安排了下一次尝试，`result.automatic_retry` 与 SSE 的 `model_retry_scheduled` 都会给出序号与时间。用原任务 ID 和最近的 SSE 游标即可观察续跑。[任务恢复实测](../deploy/P70_MODEL_RETRY.md)

会话签发仅供本机调用，每分钟最多 12 次。HTTP 与 MCP 共享每会话每分钟 120 次请求限额。单进程每分钟最多接纳 480 次已认证请求，尚未确认的有效格式凭据另有每分钟 480 次校验尝试额度。调用方收到 `rate_limited`、`ingress_rate_limited` 或 `auth_rate_limited` 时，按 HTTP 429 的 `Retry-After` 退避。单个请求体最多 16 KiB，单实例同时运行一个模型任务、四个直接工具调用和十六个 SSE 流。HTTP 通信依赖本机回环。外部部署需要另行确定身份签发、TLS、代理和跨进程限额，并完成多实例验收。[限流对照与复现](../deploy/P96_SESSION_RATE_ISOLATION.md)

共享实例可配置每会话 SSE 配额。客户端收到 `429 session_stream_full` 或 `503 stream_full` 时，按响应的 `Retry-After` 等待后使用原任务游标重连。[配置与实测](../deploy/P72_SSE_ADMISSION.md)

任务库短暂锁定时，查询返回 `503 store_busy` 和 `Retry-After: 1`。已开始发送的 SSE 流会给出 `retry: 1000` 后正常结束。重连时使用最后一条任务事件的 `Last-Event-ID`。[跨进程锁争用实测](../deploy/P88_STORE_READ_BACKOFF.md)

任务库文件不可访问时，查询返回 `503 store_unavailable`，事件流采用相同的重连口径。原库恢复后，可继续查询原任务或按原游标重连。后台调度异常退出时，`/ready` 报告 `task_store.code=dispatcher_stopped`。[任务库恢复实测](../deploy/P92_TASK_STORE_REAPPEARANCE.md)

需要在客户端退出后继续跟踪同一任务时，使用本地持久客户端。以下命令沿用前面签发的会话。第二条调用读取原日志，服务使用非默认端口时，两次调用均传入同一个 `--port`。

```powershell
$env:PROFILER_SESSION_TOKEN = $session.token
& $profilerPy -m agent.task_client --journal tmp/graph-task.sqlite --question "How does cudaGraphLaunch reduce host overhead?"
& $profilerPy -m agent.task_client --journal tmp/graph-task.sqlite
```

每个日志跟踪一个任务。可用 `--spec` 传入完整的任务规格 JSON。客户端按照 HTTP 和 SSE 的退避提示重试，已收到的完整事件会写入日志。达到 `--wait-seconds` 时返回退出码 3 和当前游标。服务返回 `answered`、`partial_answer` 或 `insufficient_evidence` 时，客户端输出终态答复并以退出码 0 结束。服务记录任务失败或取消时返回退出码 4。终态结果可以离线读取，日志按私有诊断资料保存。[客户端故障演练](../deploy/P93_DURABLE_TASK_CLIENT.md)

服务执行总预算耗尽时，任务终态为 `failed`，原因是 `time_budget_exhausted`。日志保留已完成的工具回执，可在服务停止后导出和复算。[执行截止回执](P131_EXECUTION_DEADLINE_RECEIPTS.md)

工具超时、异常退出或繁忙，且后续查询仍无法完成核验时，任务终态为 `failed`。失败回执指向发生问题的工具调用，已经取得的回执仍可复核。后续查询取得足够证据时，可正常返回带引用的答复。[工具故障与查询恢复](P132_OPERATIONAL_TOOL_RECEIPTS.md)

对明确请求登记文档事实和版本的查询，核验器可以用已检索的支持段落修正模型引错的证据编号。修正记录指向原模型声明，离线工具可用相同的文档回执复算。[文档引用修复](P133_DOCUMENT_CITATION_REPAIR.md)

工具参数校验失败时，反馈会说明登记字段的类型、范围或允许值。调用方可以按提示重新提交，失败调用不执行检索。[工具参数反馈](P134_TOOL_ARGUMENT_FEEDBACK.md)

工具次数或上下文预算阻止任务继续时，任务终态为 `failed`。回执记录阻断时的预算、工具次数或上下文各部分字节数。已经取得的工具证据仍可离线复算。[预算失败回执](P135_TASK_BUDGET_RECEIPTS.md)

同一任务库可配置备用网关。命令增加 `--fallback-port 8766`，保留原来的主 `--port` 和任务日志。客户端先确认主网关所用的任务库，遇到连接中断或 SSE 配额用尽时再核对备用网关并沿用已保存的事件游标。两个网关分别按各自的 `Retry-After` 退避。[连接中断实测](../deploy/P118_GATEWAY_FAILOVER.md) · [SSE 配额满载实测](../deploy/P123_STREAM_CAPACITY_FAILOVER.md)

```powershell
& $profilerPy -m unittest discover -s agent/tests
& $profilerPy -m unittest discover -s agent/service_tests
& $profilerPy -m agent.service_smoke --output tmp/service-smoke.json
& $profilerPy -m agent.service_smoke --model --output tmp/service-model-smoke.json
```
