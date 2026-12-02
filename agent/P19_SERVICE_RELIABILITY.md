# 持续负载、写锁恢复与证据库重建

RTX 3090 上的真实模型服务在突发登记时出现 SQLite 写锁错误。服务现将单进程写事务串行化，争用持续时通过 HTTP 503 和重试间隔通知客户端。客户端对任务登记沿用相同的请求 ID。后台启动遇到同一错误且任务仍处于待运行状态时，服务自动再试一次。故障注入覆盖了外部连接持锁、有界重试和同一请求恢复。

## 真实服务负载

在 Windows 回环服务上运行 Qwen3 32B，使用一个模型执行槽、四个会话和 12 个客户端并发位。每轮安排 480 秒，每 6 秒发起一个任务，每第八个周期增加两个同时到达，合计 98 次到达。12 道公开开发题轮换，覆盖版本化文档、同批比较、跨批拒答、Profiler 区间与无摘要拒答。时延从计划到达算到取回终态，包含排队和重试。P95 采用最近秩，只统计完成任务。

| 指标 | 修复前 | 第一轮复测 | 第二轮复测 |
| --- | ---: | ---: | ---: |
| 计划到达 / 完成 | 98 / 96 | 98 / 96 | 98 / 97 |
| 核验通过 / 完成 | 96 / 96 | 95 / 96 | 97 / 97 |
| 整轮时长（秒） | 491.70 | 503.13 | 480.04 |
| 端到端 P50 / P95（秒） | 8.48 / 34.00 | 14.87 / 46.71 | 8.55 / 45.23 |
| 排队与准入 P95（秒） | 28.30 | 44.20 | 43.72 |
| 执行槽忙碌重试 | 338 | 560 | 460 |
| 完成项中被更晚到达请求越过的任务数 | 25 | 40 | 28 |

修复前第 69、70 项在登记时未进入任务库，服务日志显示 `BEGIN IMMEDIATE` 抛出 SQLite `database is locked`。第一轮复测中，两项均完成，两次登记收到的 503 都以同一请求 ID 重试成功。第 18 项启动时遇到 `store_busy`，事件保留错误且任务仍待运行。第 84 项未在客户端 75 秒等待上限内取得执行槽，随后取消。第 79 项的官方文档检索未覆盖所需原文，核验器保守拒答，未通过本题门槛。[修复前记录](p19-evidence/baseline/) · [第一轮复测](p19-evidence/first-retest/)

第二轮有一次登记争用，由客户端重试后完成登记。98 个任务均已登记，未观测到后台写锁错误。第 32 项在 75 秒内未获得执行槽并取消，其余 97 项均完成且通过核验。当前执行槽按客户端重试竞争，第 67 项在第一轮等待时有 14 个更晚到达的请求先取得执行槽。文档漏检另取四组真实查询作离线回放，原窗口命中三组，展示前三条时命中四组。两项结果分别用来定位排队规则和候选窗口，本轮保留原调度和检索窗口。[第二轮复测](p19-evidence/second-retest/) · [服务状态计数](p19-evidence/second-retest-service-events.json) · [查询回放](p19-evidence/document-query-replay.json)

在第二轮压测结束后单独发起真实文档任务，启动期间持有外部写锁约 4.7 秒。服务接受启动请求，后台执行只重试一次，随后完成文档检索和答案核验，SSE 续读保留完整终态。[真实后台恢复回执](p19-evidence/worker-retry-probe.json)

另用独立 SQLite 连接持写锁。实际接口约 3.34 秒返回 `503 store_busy` 和一秒重试指示。释放锁后，相同请求两次均返回 201，任务 ID 一致。数据库中该会话只有一个任务，事件记录一次登记和一次幂等命中。[持锁结果](p19-evidence/lock-probe.json)

每轮的独立限流探针在同一会话得到 120 个 404，第 121 个请求收到 429 和 60 秒重试指示，另一会话仍收到其应有的 404。已完成任务还核对跨会话查询、健康端点、SSE 断开续读、事件顺序、工具事件次数、回执哈希和评分汇总。累计结果来自单设备、单模型槽和固定开发问题。尾延迟和争用仍需在独立负载分布和更多设备上验证。Windows 和 WSL 各通过 105 项回归。

## 证据库重建

从固定的 Git 报告发布和相同官方文档缓存分别在 Windows、WSL 重建。原库和两个重建库的 SQLite 文件哈希均不同。评测配置 v3 对索引中的逻辑记录做规范序列化，保留检索使用的顺序，单独验证每项登记资料的大小和哈希。建库时间和 SQLite 文件页布局不参与跨工作区身份比对。单次评测前后仍检查本地字节指纹。

三处工作区生成相同配置，11 个工具回执逐项一致，包括正常查询和版本缺失、跨批冲突、缺少 Trace 摘要三类拒绝。可用候选配置冻结 RAG、固定流程、证据约束 Agent 三个评测臂。目前独立评审批次和独立语义评分计数均为 0。[重建核验](p19-evidence/rebuild-audit.json) · [候选配置](p19-evidence/evaluation-config.json)

在 WSL 重建的资料库上，用同一候选配置复跑两道已知题，共六个模型评测单元。三个评测臂各通过一题。RAG 和固定流程缺少跨批冲突回执，Agent 复现了官方文档命中窗口遗漏。这两道题用于检查冻结配置可运行及复现失效路径。[评测复跑](p19-evidence/evaluation-smoke/summary.json)

## 复现

按[交付入口](../deliveries/profiler-agent/REPRODUCE.md)准备模型和证据库，按[开发集说明](EVAL_SPLIT.md)生成公开题目和标注。回放从原始回执重新评分，核对延迟和状态汇总，不重新请求模型。

```powershell
& $py -m agent.audit_service_soak --summary agent/p19-evidence/baseline/summary.json --archive agent/p19-evidence/baseline/receipts.zip --questions tmp/unified-development/questions.json --labels tmp/unified-development/labels.json --output tmp/baseline-audit.json
& $py -m agent.audit_evidence_rebuild --root tmp/original --root tmp/rebuilt-windows --root tmp/rebuilt-wsl --output tmp/rebuild-audit.json --write-config tmp/evaluation-config.json
```

复测使用独立任务数据库和输出目录。另开终端启动[本地服务](P09_SERVICE.md)，再运行负载脚本。也可分别回放第一轮和第二轮复测的原始回执。

```powershell
& $py -m agent.soak_model_service --port 8765 --seconds 480 --interval 6 --burst-every 8 --questions tmp/unified-development/questions.json --labels tmp/unified-development/labels.json --output tmp/soak --case docs-graph-host --case legacy-large-encoder-delta --case p00-sequence --case trace-wide-short-coverage --case legacy-ffn-graph-w10-absent --case encoder-cross-protocol-comparison --case docs-profiler-activity-selection --case p00-ffn-delta --case legacy-sequence --case trace-ordinary-eager-no-summary --case missing-doc-version --case docs-profiler-shapes-cost
```
