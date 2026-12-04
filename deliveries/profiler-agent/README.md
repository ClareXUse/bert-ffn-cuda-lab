# Profiler Agent 交付报告

项目从实验数据、固定版本源码和 PyTorch 文档中取得证据，复算 RTX 3090 的 eager / CUDA Graph 计时差异，并核对准备和采样流程。交付包含受限的模型工具调用、HTTP/SSE/MCP 和可追踪的任务恢复。独立留出评测仍待验收。

审查端可用一条命令从固定素材重建证据、运行临时服务并生成可离线复核的审查包。HTML 证据页展示计时对照、引用和任务回执。压缩包还收录就绪及恢复验证，以及近期开发展示的 15 个诊断任务。预览命令可另行加入本机固定模型做真实三源诊断。[完整审查交付](REPRODUCE.md#一次运行完整审查交付) · [近期诊断离线核验](P127_OFFLINE_SCOPED_DIAGNOSTICS.md) · [留出证据隔离](../../agent/P48_HOLDOUT_EVIDENCE_ISOLATION.md)

## 实验范围

| 工作 | 已验证的证据 | 测量边界 |
| --- | --- | --- |
| 导师 CPU 基础任务 | Ryzen 9 8945HS / WSL2 上复现 Bias + ReLU，四种形状、两轮共 400 条样本。输入、汇总和原始 CSV 均保留。 | 同一实现的初始基线，误差与性能统计按原任务定义。[CPU 报告](../../reports/week01-cpu-8945hs-wsl/REPORT.md) |
| RTX 3090 GPU 扩展 | 旧批 45 个计时进程、9,000 条采样。P00 两批正式协议复测共 24 个进程、4,800 条采样，第二批 2,400 条进入 Agent 索引。 | 旧批有额外 Graph replay 预热，采样内夹有检查和写入。P00 统一了正式预热并把检查和写入移出采样。模式准备仍有区别，单卡计时记录不支持算子融合收益。[旧批](../../reports/round02/3090-validation/REPORT.md) · [P00 报告与数据](https://github.com/ClareXUse/bert-ffn-cuda-lab/blob/cc6703e5b621d5d30a3e3b7b9178a198086d5f7e/reports/protocol-retest-20261202/REPORT.md) |
| Profiler Agent | 索引登记 167 条运行和 20,500 条历史计时采样，包含 RTX 3090 Windows、WSL 基线，以及 RTX 4070 Laptop 早期原生基线和第二轮诊断。 | 发布预检包含 156 道公开开发题。留出目录记录七个候选证据组，其中新接入批次的时钟异常轮保留原始记录并从计时答复中排除。[早期基线](../../agent/P76_LAPTOP_NATIVE_EVIDENCE.md) · [分协议计时对照](../../agent/P128_SEPARATE_PROTOCOL_COMPARISONS.md) · [Profiler 周期诊断](../../agent/P149_PROFILER_CYCLE_DIAGNOSIS.md) |

## 演示

本轮使用固定 Qwen3 32B 和真实读取工具。HTTP 演示由独立客户端启动任务，并以 SSE 断线续读直到终态。超时场景在本地工具测试入口注入一次故障。完整场景见[逐项记录](artifacts/final/)。

| 场景 | 结果 |
| --- | --- |
| 导师预热案例 | 用旧批运行元数据及两段源码，核对额外 replay 预热和采样间检查、CSV 写入。 |
| 旧协议三源联合查询 | FFN B8/S512、标记预热 100。三个独立进程的 P50 中位数为 eager 2.1994 ms、Graph 2.2395 ms，差异 +1.8245%，分母为 eager。结论附源码与 PyTorch 2.7 图机制引用。 |
| P00 三源联合查询 | FP16 encoder B1/S128、正式预热 100。eager 2.7197 ms、Graph 1.3097 ms，差异 −51.8449%，分母为 eager。两组各 3 个进程，每进程 200 条原始样本。引用数值、阶段源码和官方文档。 |
| 指定文档版本缺失 | 实际查询 2.5 后返回证据不足，未跨版本引用。 |
| 工具超时恢复 | 首条文档检索经故障注入超时，第二条不同查询取得真实 PyTorch 2.7 证据。 |

首轮 P00 联合任务用尽 8 次工具预算。复测对明确指定三类来源、批次、形状和预热次数的请求先取证，再由模型选择已核验的陈述。旧协议联合题使用 5 次工具调用，P00 使用 6 次。首次失败和复测都已保存。该机制验证了两种协议的指定问题，开放式联合诊断仍以独立题集检验。[首轮 P00 失败](artifacts/initial-joint-p00.json)

同一模型在六道开发题上比较自主策略与服务策略，两者的整题门槛均为 4/6。数值、单位和分母检查各从 6/12 提升到 9/12，状态判断从 4/6 升到 5/6。两种策略都还有引用或核验失败。样本用于观察开发差异，独立评审计数为 0。[配对评测配置、逐题结果与统计](artifacts/policy-study/)

同一 Qwen3 32B 在六道新增 Trace 与多条官方文档联合题上从 1/6 提升到 6/6，另有 32 道原有多源题从 28/32 提升到 32/32。公开开发分数用于比较候选实现，后续以独立留出题检验。 [Trace 与多条官方文档的联合核验](../../agent/P85_TRACE_MULTIPLE_DOCS.md)

从空目录重建证据库时，四份实时 PyTorch 页面的 HTML 文件哈希发生变化，抽取的正文、标题、锚点及正式记录引用的段落均与发布快照一致。新库保留实际下载和原发布两份摘要。[重建记录](artifacts/prepared-live.json)

部署方面，Windows 和 Linux 回归与 Linux 实际 Compose 启动通过。原生 WSL pgvector 入库 330 条向量，5 组过滤查询的 Top 5 与 SQLite 一致。Compose 用测试夹具核对接口、模型端点和数据库健康；真实模型演示在 Windows 独立环境完成。[部署说明](../../deploy/README.md)

[最小复现命令](REPRODUCE.md) · [技术与求职证据矩阵](PROJECT_EVIDENCE.md)
