# P12 可复现部署

Windows 和 WSL 上的本地 API/MCP 按[服务说明](../agent/P09_SERVICE.md)启动。Docker Compose 面向 Linux Docker Engine，在宿主回环地址提供 API 和 Ollama。可选的 PostgreSQL 位于 Compose 私有网络，schema 安装 pgvector。服务依赖镜像、Python 包和已登记的模型使用固定版本。

## Linux Compose

1. 准备只读证据目录，其中包括 `reports/`、已构建的 `evidence.sqlite` 与 `corpus.sqlite`。按[数据工具说明](../agent/README.md)生成快照，停写后再用于部署。
2. 准备 Ollama 模型目录，其中含 `blobs/` 和 `manifests/` 两个子目录。先启动证据服务时，可以配置包含这两个子目录的空目录。复制 [.env.example](.env.example) 为 `deploy/.env`，填写证据和模型目录的绝对路径。使用已固定的 Qwen3 32B 进行真实模型任务。先确认宿主的 8765 与 `PROFILER_MODEL_PORT`（默认 11434）未被其他进程使用。
3. 从仓库根启动证据服务，随后可单独启动 Ollama。Compose 在证据入口检查 `/ready`，模型容器用 `ollama list` 探测端点，并由应用的 `/ready/model` 检查登记模型。省略服务名会启动基础配置中的两个服务。

```bash
docker compose --env-file deploy/.env -f deploy/compose.yaml config --quiet
docker compose --env-file deploy/.env -f deploy/compose.yaml up --build --wait --wait-timeout 180 profiler
curl -fsS http://127.0.0.1:8765/ready
docker compose --env-file deploy/.env -f deploy/compose.yaml up --wait --wait-timeout 180 model
curl -fsS http://127.0.0.1:8765/ready/model
```

进程存活使用 `/health`。证据就绪和模型就绪均返回各依赖的检查状态，失败时使用 503 和 `Retry-After: 1`。模型元数据探测有一秒预算，检查结果共用一秒缓存。配置空模型目录时，`/ready` 可通过，`/ready/model` 会报告缺少登记模型。[部署与探测实测](P69_SERVICE_READINESS.md)

服务的任务库和 OTel 尾迹保存在 `task_state`。配置保留 P09 回环授权。基础配置使用只读 SQLite 资料和 BM25，可以在 `PROFILER_PG_PASSWORD_FILE` 未设置时启动。部署 PostgreSQL 和验证向量排序使用下方的附加配置。

能够由已核验回执直接完成的任务可在 Ollama 离线时结束。首次生成前失败会保留任务为 `queued`，任务查询中的 `result` 带有 `stop_reason` 和 `retryable: true`。`model_unavailable` 对应连接失败，`model_not_installed` 表示服务已连接但模型清单中缺少所需模型。模型恢复且原任务预算仍有剩余时，使用同一任务 ID 调用 `POST /v1/tasks/{task_id}/resume`，继续使用已保存的工具回执。[真实模型故障复现](../agent/P27_MODEL_OUTAGE.md)

客户端可在入队请求上加 `/resume?retry_model=true`，让服务在模型准入暂时失败后按 1、2、4 秒退避自动续跑。等待占用原队列配额，其他已可运行的任务可以先执行。退避时间和剩余预算随任务库存储。任务查询和 SSE 提供尝试序号、计划时间和截止时间。[自动续跑对照](P70_MODEL_RETRY.md)

`PROFILER_MODEL_PORT` 同时配置 Compose 中的 Ollama 和 Profiler，模型地址使用 IPv4 回环。直接运行服务时可用 `--model-port` 覆盖此值。两个独立实例可以共用只读证据，分别使用自己的 API 端口、任务库和模型端口。[双实例故障隔离实测](P73_MODEL_ISOLATION.md)

两个独立任务库的服务若共用一个模型端点，可用同一 `--model-slot-file` 限制为一个共享生成槽。等待的任务留在各自队列，启用证据槽的实例仍可处理已识别的只读任务。[共享模型容量配置与对照](P112_SHARED_MODEL_CAPACITY.md)

同一主机可让队列调度进程与额外 API 网关共用一个本地任务库。网关用 `--gateway-only` 启动，在单独的端口提供 HTTP、SSE 和 MCP，模型任务仍由唯一的调度进程执行。[共享任务库的双进程实测与配置](P104_SHARED_STORE_GATEWAY.md)

网关和调度进程分别启用 `--telemetry-file` 并使用各自的文件时，可以用同一个 `trace_id` 查找入队请求、后台执行和模型重试。执行记录的 `parent_id` 指向首次成功入队的请求 span。来源是服务内部生成的追踪上下文。[跨进程与重启实测](P117_DURABLE_DISPATCH_TRACING.md)

在同一主机运行备用网关时，持久客户端可配置 `--fallback-port`。客户端核对两个端口是否访问同一份任务库，随后在主连接中断或 SSE 配额用尽时从备用端口续读原任务。[连接中断实测](P118_GATEWAY_FAILOVER.md) · [SSE 配额满载实测](P123_STREAM_CAPACITY_FAILOVER.md)

日志已绑定任务库时，主端口返回非 JSON 502、503 或 504 也可触发切换。客户端遵守原端口的 `Retry-After`，并在继续任务前核对备用端口的任务库标识。[代理故障实测](P147_PROXY_GATEWAY_FAILOVER.md)

配置备用端口并绑定任务库后，单次网关操作的时限为 CLI 等待预算的三分之一，最多 6 秒。响应头、正文或 SSE 停滞时可改从备用端口读取，沿用当前任务和已保存游标。[响应停滞实测](P148_STALLED_GATEWAY_FAILOVER.md)

本地服务可用 `agent.service --separate-evidence-worker` 启用一个有界证据槽。Compose 部署可在 `deploy/.env` 中设定 `PROFILER_SEPARATE_EVIDENCE_WORKER=1`，随后用上面的 `up ... profiler` 命令应用配置。设置为 `0` 可恢复默认单槽。主槽忙时，证据槽可以处理已识别的 Trace 缺证、跨协议拒答和范围明确的登记计时缺证请求。两槽共享队列容量。[混合负载实测](../agent/P29_EVIDENCE_DISPATCH.md) · [计时证据槽](P57_TIMING_EVIDENCE_DISPATCH.md)

Linux Compose 对照覆盖了 16 个队列位置全部占用、取消后重新接纳，以及模型返回错误后的续跑。开启独立证据槽后，模型阻塞期间有 2/2 个已知缺证任务完成。全部任务结束后重建服务容器，任务结果和 SSE 历史仍可核对。[满队列与容器重建实测](P30_COMPOSE_EVIDENCE_WORKER.md)

HTTP 服务重启后会在原租约到期时自动恢复已排队的任务。原任务墙钟预算仍有效，超时的任务会结束。继续查询原任务和 SSE 历史即可确认复用了哪些回执。[运行中断恢复实测](P31_ACTIVE_LEASE_RECOVERY.md)

升级前可用 `python -m agent.queue_preflight` 从候选环境只读检查旧任务库。停下旧调度器后，候选服务启动时会核对持久队列已绑定的来源与实现签名，发现不匹配时返回退出码 3 并保留原队列与检查点。已登记但还未绑定快照的任务可以随候选服务正常派发。需要提前核对模型时为预检命令加 `--check-model`。[跨版本演练与复现](P97_QUEUE_UPGRADE_PREFLIGHT.md)

支持接纳控制的旧实例可在升级前用 `python -m agent.task_admission --store <任务库> close --wait-seconds 30` 关闭新任务接纳，并等待已接纳的任务排空。看到 `drained: true` 后即可停止旧实例并执行候选版预检。关闭状态随任务库跨重启保留，验证新版本后用同一命令的 `open` 操作恢复接纳。[排空操作与实测](P98_TASK_DRAIN.md)

单实例 Compose 镜像升级可使用 `python -m deploy.compose_rollout`。该命令检查当前配置，排空已接纳任务，用候选镜像做一次队列预检，然后切换镜像并等待就绪。候选镜像启动失败时回到已记录的上一镜像。[镜像切换、回滚与复现](P99_COMPOSE_ROLLOUT.md)

升级进程异常退出后，使用相同的 Compose 配置和镜像覆盖文件加 `--recover`。命令核对持久记录中的 Docker 引擎、配置、镜像和任务卷，再继续已确认的切换或恢复上一镜像。如果 Docker 更换容器的动作仍未确认，接纳状态保留，需先人工核对实际容器。[进程中断恢复](P102_COMPOSE_INTERRUPTION_RECOVERY.md)

提交持久排队时，可以调用 `POST /v1/tasks/{task_id}/resume?queue_wait_seconds=5` 给本次入队设置等待上限，范围为 0.1 到 300 秒。超出上限仍未开始的任务会结束为 `failed`，结果与 SSE 中可查到 `queue_wait_timeout`。调度器按已知的最近持久期限唤醒。重复 `/resume` 使用原入队记录，开始运行后的任务使用自己的执行预算。省略等待上限继续使用原排队行为。[突发入队对照](P39_QUEUE_WAIT_LIMIT.md) · [共享生成槽下的到期实测](P113_QUEUE_EXPIRATION_TIMERS.md)

共享服务可设 `PROFILER_SESSION_QUEUE_LIMIT=8`，给每个会话限定最多 8 个持久队列条目，包括已从该队列开始执行、尚未结束的任务。本地服务等价参数为 `--session-queue-limit 8`。设置范围为 0 到 16，0 表示只使用全局容量上限。会话容量用尽时返回 `429 session_queue_full` 和 `Retry-After: 1`，全局容量用尽时返回 `503 queue_full`。[双会话突发对照](P40_SESSION_QUEUE_LIMIT.md)

模型队列默认按全局 FIFO 派发。共享实例可设置 `PROFILER_QUEUE_POLICY=session-round-robin`，或用 `--queue-policy session-round-robin`，让上次模型派发最早的会话先取得下一次派发。同一会话的待派发任务按入队顺序处理。首次参与的会话用队首入队事件确定顺位。模型槽开始执行时在 SQLite 保存轮次，重启后沿用。已占用模型槽的任务继续运行，独立证据槽的执行不占模型轮次。[三会话突发对照](P62_SESSION_QUEUE_FAIRNESS.md)

启用独立证据槽时，FIFO 派发会跳过本进程正在执行的证据任务，空闲的模型槽可处理下一项。真实 Qwen3 32B 的受控对照验证了先后关系和排队超时行为。[双槽 FIFO 实测](P86_INDEPENDENT_LANE_DISPATCH.md)

支持目录句柄的平台会复用登记文件的父目录，缩短快照复核的路径解析。WSL 跨盘试验核对了完整指纹、符号链接边界和 HTTP 排队行为。[跨盘复核实测](P87_SNAPSHOT_PATH_RESOLUTION.md)

SSE 在同一服务进程提交任务事件后唤醒相应订阅。订阅每秒还会读取一次 SQLite，以获取其他进程提交的事件。重连时使用该任务最近收到的 `Last-Event-ID`，服务从已保存记录继续发送。[空闲读取与重连对照](P41_SSE_NOTIFICATIONS.md)

SQLite 短暂锁定时，查询支持 HTTP 退避，已打开的事件流支持按原游标重连。[锁争用与恢复实测](P88_STORE_READ_BACKOFF.md)

任务库暂时不可访问时，任务请求返回 `503 store_unavailable` 和 `Retry-After: 1`。原库重新可访问后，调度循环按持久队列、租约和预算继续执行。若就绪检查报告 `dispatcher_stopped`，先排查调度故障并重启服务。[任务库恢复实测](P92_TASK_STORE_REAPPEARANCE.md)

脚本或本地排查可以用 `python -m agent.task_client` 持久保存请求标识、任务 ID 和 SSE 游标。客户端重新运行时可接着跟踪已有任务，已保存的终态答复支持离线读取。服务追踪为事件流记录经校验的 `event_after`，可跟客户端日志中的游标核对。[客户端调用方式](../agent/P09_SERVICE.md) · [进程中断恢复实测](P93_DURABLE_TASK_CLIENT.md)

`GET /v1/tasks/{task_id}?include_event_receipt=true` 为终态附带该任务的事件总数和最后一个事件 ID。持久客户端用两项数据检查日志，补齐事件后才保存离线结果。支持旧服务无事件计数的响应和旧版离线日志，二者按本地终态事件检查可读性。[终态事件完整性实测](P103_TERMINAL_EVENT_RECONCILIATION.md)

普通任务可从客户端日志导出单独的证据文件，在服务关闭后复核事件、引用和工具回执。审查端有对应的登记资料库时，还可以重新执行可复算的工具调用。[单任务导出与离线复核](P108_PORTABLE_TASK_EVIDENCE.md)

失败和取消的任务可用同一命令导出故障回执。审查输出会列出已记录的故障原因、重试和工具证据。[失败任务复现与离线审查](P109_PORTABLE_FAILURE_EVIDENCE.md)

共享服务可设 `PROFILER_SESSION_STREAM_LIMIT=4`，限制每个会话同时打开的 SSE 流。本地服务等价参数为 `--session-stream-limit 4`。允许值为 0–16，默认 0 表示仅启用进程级 16 条上限。会话配额用尽返回 `429 session_stream_full`，进程配额用尽返回 `503 stream_full`，两种响应均含 `Retry-After: 1`。[五会话突发实测](P72_SSE_ADMISSION.md)

运维人员可从持久任务库生成只读汇总。本地运行 `python -m agent.task_health --store tmp/release-tasks.sqlite`。Compose 可执行 `docker compose --env-file deploy/.env -f deploy/compose.yaml exec -T profiler python -m agent.task_health --store /state/tasks.sqlite`。默认查看最近一小时登记的任务，可通过 `--since` 指定带时区的起点。输出包含状态、终止原因和各段耗时的有效样本数。[运维汇总与恢复实测](P42_TASK_HEALTH.md)

启用服务的 `--telemetry-file` 后，运行 `python -m agent.request_health --spans tmp/release-agent-spans.jsonl` 查看 HTTP 状态、拒绝原因，以及各路由发出响应头前的耗时和请求总时长。Compose 中的追踪位于 `/state/agent-spans.jsonl`。`--since` 按请求 span 的结束时间过滤，默认读取整份文件的完整记录。旧版缺少结束时间的记录另行计数。[HTTP 拒绝原因实测](P43_REQUEST_HEALTH.md)

直接启动时加 `--prometheus-metrics`，或在 Compose 环境中设 `PROFILER_PROMETHEUS_METRICS=1`，可以在回环地址 `http://127.0.0.1:8765/metrics` 抓取请求数、拒绝原因、在途请求数和两种延迟直方图。计数按服务进程保存。旧日志中缺少响应头计时的记录会保留其总时长，响应头耗时的分母只包含有该字段的记录。[监控指标与实测](P95_HTTP_METRICS.md)

调度进程的 `/metrics` 还提供持久队列容量、排队状态、最长等待秒数、执行槽占用和接纳开关。网关端口继续提供本进程的 HTTP 指标。任务库暂不可读时，`profiler_scheduler_queue_snapshot_available` 为 0，队列样本暂不发布。[积压、模型退避与任务库恢复实测](P120_SCHEDULER_METRICS.md)

HTTP 429 的拒绝原因可区分会话频率上限 `rate_limited`、进程接纳上限 `ingress_rate_limited` 和未确认凭据校验上限 `auth_rate_limited`。每项都带有 `Retry-After`，并可在 HTTP 日志和 Prometheus 中核对。[多会话对照](P96_SESSION_RATE_ISOLATION.md)

需要限制追踪日志的磁盘占用时，在 `deploy/.env` 设置 `PROFILER_TELEMETRY_SEGMENT_BYTES=8388608` 和 `PROFILER_TELEMETRY_RETAINED_SEGMENTS=4`。直接启动服务可用 `--telemetry-segment-bytes 8388608 --telemetry-retained-segments 4`。这个例子最多保留 4 个 8 MiB 的受管分段，其中包括当前分段。基础路径上的旧 JSONL 可单独读取。每个路径由一个服务进程写入。开启分段后，用 `--segments` 汇总当前保留的文件，读取期间被轮转删除的分段单独计数。[分段追踪实测](P83_TELEMETRY_SEGMENTS.md)

```bash
docker compose --env-file deploy/.env -f deploy/compose.yaml exec -T profiler python -m agent.request_health --spans /state/agent-spans.jsonl --segments
```

## 备份和恢复任务库

服务运行期间可用 SQLite 备份接口复制同一个读快照。备份包中的数据库包含已提交的任务、会话、队列和事件。工具检查 SQLite 结构和外键并记录 SHA256。把 `tasks.sqlite` 和 `manifest.json` 一起保存在受访问控制的位置。包中含任务文本、结果和会话凭据摘要。

```bash
python -m agent.task_backup backup --store tmp/release-tasks.sqlite --output tmp/private-task-snapshot
python -m agent.task_backup verify --snapshot tmp/private-task-snapshot
python -m agent.task_backup restore --snapshot tmp/private-task-snapshot --output tmp/recovered-tasks.sqlite
```

Compose 可在服务容器里运行同一命令。当前任务库路径是 `/state/tasks.sqlite`，备份包可先写入该卷中的新目录。恢复地址使用支持硬链接的本地文件系统，目标库及其 SQLite 伴随文件须为空闲新路径。恢复后用原来的证据和模型配置启动检查实例，让服务的 `--store` 指向恢复库。切换处理流量前停止旧实例。租约、任务预算和排队期限仍以原记录为准。数据库快照之外的证据和模型文件按各自部署流程保管。[恢复实测](P56_TASK_BACKUP.md)

要缩小历史快照，可对已核验的备份生成新的压缩备份。工具只移除已经结束、且工具轨迹完整保存在结果中的检查点。保留输入包、待续跑任务、终态结果、事件和请求标识。整理在新目录的私有副本中进行，需要为 SQLite 数据重排留出临时磁盘空间。新包可继续用 `verify` 和 `restore` 检查与恢复。[压缩备份实测](P84_TASK_BACKUP_COMPACTION.md) · [SQLite VACUUM](https://www.sqlite.org/lang_vacuum.html)

```bash
python -m agent.task_backup compact --snapshot tmp/private-task-snapshot --output tmp/private-compacted-snapshot
python -m agent.task_backup verify --snapshot tmp/private-compacted-snapshot
```

## 向量后端验证

需要本地 PostgreSQL 时，在 `deploy/.env` 单独设置 `PROFILER_PG_PASSWORD_FILE`，将 `compose.pgvector.yaml` 追加到基础配置。附加配置沿用 `database` 服务名、镜像、初始化脚本和同一项目的 `postgres_state` 卷。现有部署中的数据库可以继续使用这个卷。启动、停止或查看该数据库时，在命令中带上两份配置。[Docker Compose 配置合并说明](https://docs.docker.com/compose/how-tos/multiple-compose-files/merge/)

```bash
docker compose --env-file deploy/.env -f deploy/compose.yaml -f deploy/compose.pgvector.yaml up --wait --wait-timeout 180 database
```

在[固定的 CPU 检索环境](../agent/RETRIEVAL_EVALUATION.md)补装锁定的数据库驱动。数据库需已启用 vector 扩展，连接信息从 `PROFILER_PG_DSN` 读入。验证程序在事务中创建临时命名空间并清理，需有该数据库的创建 schema 权限。

```bash
python -m pip install --require-hashes -r agent/pgvector-requirements.lock
python -m agent.verify_pgvector --corpus tmp/corpus.sqlite --vectors tmp/vectors.sqlite \
  --models tmp/retrieval-models --output tmp/pgvector-verification.json
```

在 WSL Ubuntu 26.04.1 用户目录解包并实际启动 PostgreSQL 18.6 和 pgvector 0.8.1，数据库仅监听 Unix socket。330 条文本向量入库，重跑未产生额外记录。5 组有记录的筛选查询与 SQLite 的 Top 5 顺序一致，候选分值的最大绝对差为 1.43×10⁻⁷。缺失版本返回空候选，错误模型指纹被拒绝。在受控 EXPLAIN 中也验证了 HNSW 索引能够被使用。数据一致性对照使用精确查询；受控计划用于检查索引接通。[本机验证记录](../agent/p12-live/)

## 测试范围

GitHub Actions 配置 Windows 和 Linux 的离线回归。Linux Compose 集成使用已发布 Trace 摘要、空模型目录和隔离的协议测试替身，验证模型不健康时的冷启动、HTTP 授权、数据库扩展和任务检查点续跑。真实 Qwen3 验证可按 [P09](../agent/P09_SERVICE.md) 和 [P10](../agent/P10_OBSERVABILITY.md) 单独执行。[Compose 实测](P28_COMPOSE_MODEL_RECOVERY.md)

本机使用 Compose 5.8.1 校验了三个服务的渲染配置。GitHub Actions 随后实际启动三个容器并通过边界探测。Windows 和 Linux 两个回归任务也通过。首次运行暴露了 Windows 测试文件句柄未关闭，以及空的只读模型挂载缺少初始子目录。验证使用合成输入和空模型目录。[通过的 GitHub Actions 运行](https://github.com/ClareXUse/bert-ffn-cuda-lab/actions/runs/46857509181)
