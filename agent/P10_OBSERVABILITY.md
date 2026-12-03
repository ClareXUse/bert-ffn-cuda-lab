# P10 请求追踪、指标与离线回放

服务可将请求及其后台任务写入 OpenTelemetry JSONL。用任务 ID 找到 agent.task，再通过 trace_id 和 parent_id 查看发起请求、模型调用、工具、文档版本解析及检索阶段。工具在子进程测量检索阶段，返回受控的阶段计时和候选摘要，由父进程挂接到工具 span。BM25、向量检索、融合和重排各有计时。Agent 的在线文档工具仍使用 BM25，混合检索与重排由检索 CLI 单独验证。

通过持久队列派发时，网关和执行进程分别记录追踪。首次成功入队的请求与恢复后的执行共用 `trace_id`，每次后台执行保留独立的 `span_id`。[跨进程实测与操作方式](../deploy/P117_DURABLE_DISPATCH_TRACING.md)

## 实测

Windows 使用真实 Qwen3 32B 和已登记的 PyTorch 文档库。定向任务先请求缺失的 PyTorch 99.1，工具返回 source_version_missing，模型给出证据不足。将请求版本改成 2.7 后重新执行，回答引用所需章节。两次都使用一次工具、两次模型调用、零次重试。明确指定版本和目标机制的这两题用于故障与链路复测。独立诊断评测仍待 P11。

| 请求版本 | 结果 | 运行墙钟 | 模型调用合计 | 工具调用合计 | 输入 / 输出 token |
| --- | --- | ---: | ---: | ---: | ---: |
| 99.1 | 缺少对应版本，拒答 | 9.541 s | 8.590 s | 0.290 s | 2835 / 47 |
| 2.7 | 文档引用通过确定性核对 | 6.174 s | 3.957 s | 0.293 s | 3100 / 68 |

WSL 在本地固定模型、CPU 和已存在的向量索引上运行一次真实混合检索。trace 包含 BM25、向量检索、融合及重排 span，其中向量检索阶段约 4.26 秒，重排约 2.85 秒。当次包含模型首次加载，耗时用于分辨阶段。Windows 和 WSL 各通过 40 项测试，其中 32 项 Agent 回归、8 项服务回归。[运行记录](p10-live/)

## 使用

按[服务说明](P09_SERVICE.md)准备环境和数据，启动命令增加 `--telemetry-file tmp/agent-spans.jsonl`。关闭选项时保持服务原运行方式。span 使用固定路由模板，候选和自由文本参数使用 SHA256；工具名、白名单枚举和计数用于定位。公开导出不写入提示词、授权头、本机路径、源码和检索原文、模型回复。可凭任务所有者的会话令牌访问原始结果，SQLite 任务库及原始记录按私有内容处理。上线集中采集、文件轮转和跨实例管理由后续部署验证。

```powershell
& $profilerPy -m agent.observability_smoke --output tmp/replay-smoke
& $profilerPy -m agent.observability --receipt tmp/private-result.json --output tmp/public-replay.json
$env:PROFILER_SESSION_TOKEN = $session.token
& $profilerPy -m agent.observability --store tmp/service.sqlite --task-id $task.task_id --output tmp/public-replay.json
```

回放读取以前保存的工具回执，检查回执结构、工具次数、引用和 token 汇总。它可以处理普通运行结果或由任务 API 返回的完整 JSON，离线执行无需模型或网络。延迟记录分模型、重试、工具和检索阶段，token 使用本机模型提供的计数。汇总中的模型与工具耗时均为归属时间，任务墙钟另列，其中还可能包含索引校验、调度和持久化。

任务 API 的终态、持久客户端输出和便携回执可直接生成公开诊断。报告记录任务终态以及原始回答状态，区分完整运行轨迹、调度检查点与无可用轨迹的三种范围。便携回执还会核对任务终态与 SSE 事件。只保存原始运行结果时，回放保留答案层口径，用于复算既有开发评分。[终态回放实测](P136_PUBLIC_TASK_REPLAY.md)

要验证混合检索和重排，请在[已有检索模型环境](RETRIEVAL_EVALUATION.md)加装锁定版本的 OpenTelemetry SDK 1.45.3。运行 `agent.retrieval` 并指定 `--telemetry-file tmp/retrieval-spans.jsonl`，查询参数选择 `method: rerank`。上述 JSONL 是 Agent 请求追踪，GPU profiler trace 使用之前的实验目录和文件。
