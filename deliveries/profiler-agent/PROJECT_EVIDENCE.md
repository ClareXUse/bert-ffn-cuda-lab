# 技术贡献与证据矩阵

项目有三部分。导师 CPU 任务提供 Bias + ReLU 基线。GPU 扩展建立并修正 BERT 的计时协议。Profiler Agent 使用已有数据做诊断，可单独展示工具编排、证据约束和服务交付。训练优化与沪上漫游属于各自的项目，此处可复用工程经验，也需分别使用各自的交付和指标。

| 模块 | 可说明的实现与设计取舍 | 复核位置 |
| --- | --- | --- |
| 实验与数据校验 | 固定模型、输入和阶段顺序。旧批保留探索结论，P00 统一正式预热，将输出检查与 CSV 保存移到采样结束。审查包用两批原始数据离线重算 12 个进程的分位数和对比分母。 | [P00 测量实现](https://github.com/ClareXUse/bert-ffn-cuda-lab/blob/8aa38030e068600895bc1a8169f1ed8adbe0f7fb/scripts/timing_protocol.py) · [原始采样复算](P90_OFFLINE_RAW_TIMING.md) |
| 多源检索与核验 | 数值通过 CSV 工具生成带范围的回执。代码以运行记录的提交为准，文档校验版本和段落。联合提问在限定范围内先获取三类证据，模型选择可核验的陈述。Trace 问法复测核对字段范围、排除条件和缺证。 | [工具契约](../../agent/runtime_tools.py) · [联合取证](../../agent/joint_evidence.py) · [核验规则](../../agent/claim_verification.py) · [Trace 问法对照](../../agent/P63_TRACE_OUTPUT_VERBS.md) |
| 任务、权限与服务 | FastAPI、SSE、MCP 共用只读工具规则。SQLite 任务检查点保存未执行队列与历史回执，客户端隔离和取消经过回归。 | [任务实现](../../agent/task_store.py) · [服务验证](../../agent/P09_SERVICE.md) |
| 故障与观测 | 模型和工具分别计时；失败可关联请求 ID、保留终态，重放时只读历史记录。区分真实服务故障、夹具和可控注入。 | [回放说明](../../agent/P10_OBSERVABILITY.md) · [演示记录](README.md) |
| 评测与交付 | 对照文档 RAG、固定工作流和 Agent，独立切换代码、案例与重排，保留退化和原始结果。审查者可一次运行得到索引重建、服务复核和带证据的诊断回执。实际 Compose 验证服务启动，原生 pgvector 与 SQLite 真数据对照。 | [开发集报告](../../agent/P11_EVALUATION.md) · [审查预览](P59_REVIEWER_PREVIEW.md) · [部署证据](../../deploy/README.md) |

## 面向 AI 应用岗位

- 构建 BERT 性能诊断 Agent，联合检索实验 CSV、固定提交源码与 PyTorch 文档。模型生成的计时结论由工具回执验证数值、范围与分母，缺失版本时明确拒答。
- 在 11 道开发题上进行 89 次真实模型对照，记录工具路径、失误和开销。通过部署后的独立客户端演示旧预热归因、三源查询与超时恢复。[逐题证据](../../agent/p11-evidence/)

## 面向 Agent 平台岗位

- 将七个只读工具接入 FastAPI、SSE 和 MCP，支持会话隔离、任务检查点、取消和断线续读。主网关退出或 SSE 配额满载时，持久客户端经备用网关续读原任务。固定 Qwen3 的会话配额实测核对了完整的 7 条事件和工具引用。用 OpenTelemetry 追溯模型或工具失败。[进程退出实测](../../deploy/P118_GATEWAY_FAILOVER.md) · [配额满载实测](../../deploy/P123_STREAM_CAPACITY_FAILOVER.md)
- 固定 Compose 环境和跨平台回归，通过独立的数据库/模型/API 健康探测；在原生 pgvector 上建 330 条向量，与 SQLite 比对 5 个过滤范围的 Top 5。[服务与部署证据](../../deploy/README.md)

简历中的三源演示属于已知场景的端到端实测。独立诊断正确率、融合算子性能、生产流量与线上吞吐仍缺相应证据。
