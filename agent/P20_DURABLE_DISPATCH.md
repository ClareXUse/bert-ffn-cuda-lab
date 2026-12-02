# 持久任务队列与文档漏检恢复

模型服务现在默认按接受请求的顺序执行。队列保存在 SQLite 中，客户端断开或服务重启后可以继续派发。文档声明因段落不匹配而未通过核验时，检索可在同一版本和同一查询下补取第三位候选。原有的文档版本、段落、内容哈希和引用关联检查继续生效。

## 调度对照

RTX 3090、Windows 回环服务和 Qwen3 32B 使用一个模型槽、四个会话。沿用 P19 的 480 秒到达计划和 12 道公开开发题，共 98 次到达。端到端延迟从计划到达算到客户端读到终态，只统计已完成任务。

| 指标 | P19 客户端竞争重试 | P20 服务端先入先出 |
| --- | ---: | ---: |
| 计划到达 / 已登记 / 已完成 | 98 / 98 / 97 | 98 / 98 / 98 |
| 核验通过 / 完成 | 97 / 97 | 98 / 98 |
| 排队超时 | 1 | 0 |
| 执行槽忙碌重试 | 460 | 0 |
| 端到端 P50 / P95（秒） | 8.55 / 45.23 | 13.35 / 22.81 |
| 最慢完成（秒） | 67.97 | 24.67 |
| 完成项中被更晚到达请求越过的任务数 | 28 | 0 |

FIFO 的 98 个原始回执显示，首次执行顺序与 SQLite 持久事件的入队顺序一致，同一模型槽的执行区间无重叠。登记和入队各遇到一次可重试的写锁，后台两项任务从已有状态继续，全部到达终态。98 次跨会话查询和运行中健康检查分别返回预期的 404 和 200。第 121 个请求的独立限流探针返回 429。P95 缩短，P50 上升，两项同时保留。本轮是两次分开运行的单设备对照。[P19 对照](p19-evidence/second-retest/summary.json) · [FIFO 压测与回放](p20-evidence/fifo-soak/)

新建服务实例打开含两个任务的原库，其中首项已有过期租约。客户端未重新提交，首项恢复执行，第二项随后开始，两个任务均完成真实请求并通过证据核验。Windows 和 WSL 各通过 109 项回归。[恢复记录](p20-evidence/restart-probe.json)

普通 POST `/v1/tasks/{id}/resume` 返回 202 表示持久接受。客户端使用状态或 SSE 的 `started` 和 `resumed` 事件确认实际开始。重复提交同一项保留原队序。原会话可以取消；队列达到 16 项时返回 `503 queue_full` 与重试间隔。已有客户端可指定 `queued=false` 即试，服务在有未派发队列时保留原队序。

## 文档对照

从 P19 的失败回执回放首个查询决策和随后被拒绝的引用。实际查询由当前语料工具执行，后续回答交给同一真实模型。三次配对中，原策略为 **0/3**，补查策略为 **3/3**。恢复各用一次限定版本的额外检索，三次均重新取得第三位的有效段落。恢复组每次用一次后续模型请求，原策略每次用两次。[失效回放](p20-evidence/document-miss/summary.json)

23 道公开开发题的 46 个全流程模型单元中，两组均通过 23 道。补查组触发了一次窗口扩展，工具调用总数从 38 到 39，模型调用总数均为 25，输入 token 分别为 52,423 和 52,885。这次对照说明新路径能处理已知失效，并记录本批调用代价。独立留出评审仍待执行。[开发集对照](p20-evidence/development-pairs/summary.json)

评测候选配置更新为 RAG、固定流程、带文档恢复的 Agent。原始证据库和 Windows、WSL 重建后再次生成相同配置，11 个代表性工具回执一致。[重建结果](p20-evidence/rebuild-audit.json) · [候选配置](p20-evidence/evaluation-config.json)

## 复现

按[交付入口](../deliveries/profiler-agent/REPRODUCE.md)准备证据库和模型，按[开发集说明](EVAL_SPLIT.md)准备题目及标注。负载命令沿用 [P19](P19_SERVICE_RELIABILITY.md) 的任务和参数并加 `--fifo`，使用独立任务库和输出目录。归档中的回执可经 `agent.audit_service_soak` 复算。

```powershell
& $py -m agent.evaluate_answers --root tmp/release-data --db tmp/release-data/evidence.sqlite --corpus tmp/release-data/corpus.sqlite --questions tmp/unified-development/questions.json --labels tmp/unified-development/labels.json --output tmp/document-pairs --arms agent_grounded agent_docs_recovery
& $py -m agent.study_doc_recovery --root tmp/release-data --db tmp/release-data/evidence.sqlite --corpus tmp/release-data/corpus.sqlite --questions tmp/unified-development/questions.json --labels tmp/unified-development/labels.json --case docs-profiler-activity-selection --failed-result agent/p19-evidence/evaluation-smoke/docs-profiler-activity-selection.agent_grounded.json --output tmp/document-failure-replay
```
