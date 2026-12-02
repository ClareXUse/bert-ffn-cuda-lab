# P06 开发轨迹与 P11 留出集

runtime_smokes.json 和 M1 的 dev_retrieval.json 都是开发集。只读索引的来源白名单排除题目、参考答案和这些轨迹。P06 的日志只用于验证工具循环、限制和故障处理。

P11 进入评测前，由独立审查端标注和保管留出题，先按题型、实验族和近重复划分，再记录题目与规则的 SHA256 以及冻结时间。模型版本、提示词、检索配置、预算和评分规则随评测提交锁定。开发端在交付固定配置之前保持留出题和答案不可见。现阶段独立留出集仍待标注和冻结。

审查端使用 `python -m agent.reviewer_preflight` 在本地检查留出标注。可先省略 `--freeze` 生成私有报告，核对近重复、未类型化来源重叠和人工检查项，再换一个报告路径执行冻结。题目和标签为 JSON 数组，使用相同 ID。每道题填写 template 和 document 或 experiment 的泄漏分组。标注记录预期决策、可接受的来源 ID 和独立人工检查项。[运行命令](../deliveries/profiler-agent/REPRODUCE.md) · [冻结评测口径](eval/RUBRIC.md)

冻结前可将开发过程中实际使用的题目合成一个清单。每个 `--member` 后依次给出一套公开题目及对应标签。组装时合并完全相同的题目和标签，并报告 ID 冲突、重复题面及成员文件摘要。审查端冻结合并后的 `questions.json` 与 `labels.json`，从 `assembly.json` 核对纳入的文件和各自哈希。

```bash
python -m agent.assemble_development \
  --member agent/eval/development-questions.json agent/eval/development-labels-v2.json \
  --member agent/eval/guided-questions.json agent/eval/guided-labels-v2.json \
  --member agent/eval/repair-questions.json agent/eval/repair-labels-v2.json \
  --member agent/eval/rerank-questions.json agent/eval/rerank-labels-v2.json \
  --member agent/eval/expanded-questions.json agent/eval/expanded-labels-v3.json \
  --member agent/eval/trace-questions.json agent/eval/trace-labels.json \
  --member agent/eval/matrix-questions.json agent/eval/matrix-labels.json \
  --member agent/eval/trace-doc-questions.json agent/eval/trace-doc-labels.json \
  --output tmp/unified-development
```

有新的公开开发题时把它们加入上述清单。留出题按照独立评审流程另行保管和核验。

P26 增加 24 道 Trace 字段覆盖题。上面的 60 题清单保留，用于重放 P24、P25 及既有对照。后续冻结独立留出集时，使用合并后的 84 题开发清单执行题目、主题和证据族重叠检查。

```bash
python -m agent.assemble_development \
  --member tmp/unified-development/questions.json tmp/unified-development/labels.json \
  --member agent/eval/trace-coverage-questions.json agent/eval/trace-coverage-labels.json \
  --output tmp/trace-coverage-development
```

评测配置 v4 为可重建的资料库保存逻辑指纹，同时在单次评测前后检查本地索引、资料和题目文件的字节指纹。可用 [P24 候选配置](p24-evidence/evaluation-config.json) 核对重建结果。冻结、正式运行、人工复核及脱敏汇总的命令见[评测完整性报告](P23_EVALUATION_INTEGRITY.md)。回放旧版配置时使用当时的评测提交。

部分拒答题的标注要求实际工具回执。输入参数和结果须同时匹配受约束的标注。仅输出证据不足，或得到无效参数和重复请求错误，无法通过这些题的确定性门槛。Profiler 数值题另核对运行标识、指标、单位与原始摘要。

完成留出评测并封存原始结果后，由审查端使用盲评工具生成评审包。评分人使用随机条目编号填写评分，审查端再将评分绑定到原记录。原始题目、标签、结果和映射密钥继续由审查端保管。[盲评与回填](P32_BLIND_REVIEW.md)

P34 增加 5 道公开分位数题。P35 再加入 4 道同步墙钟及混合口径题。P45 加入 5 道 Trace 问法对照。P47 新增两道混合 Trace 题，复用已有证据族。100 道公开题沿用原标注。留出候选保留 RAG、固定登记证据流程和 Agent 三种对照策略。P48 在冻结和运行前检查登记证据是否跨集复用。P49 接入两个未进入公开开发题的实验族。P50 增加 RTX 3090 原生基线，并按平台精度文件与 Profiler 发布隔离开发和留出。P51 在冻结前复算标注数值、校验证据来源、重放拒答回执，并在执行前重复检查。历史标签可用于复算当时的结果。[留出候选配置](p51-evidence/evaluation-config.json) · [原生基线](P50_NATIVE_BASELINE_EVIDENCE.md) · [留出发布核验](P38_REVIEW_QUORUM.md)

当前交付用一次预检生成 100 道公开题、候选配置和评分口径的可冻结副本。[当前留出候选配置](p57-evidence/evaluation-config.json) 使用文档 RAG、固定登记流程和 Agent。固定登记流程在生成前按既定规则取证。有已核验候选时由模型从候选中选择，其余情况沿用声明校验。正式汇总校验三种策略的完整题目网格，从原始工具回执、冻结标注和盲评包复核逐题结果。未登记计时指标的结构化拒答从原比较回执重放。预期拒答同时核对完成终态和显示状态。[预检与留出运行](../deliveries/profiler-agent/REPRODUCE.md#生成并核对公开评测包) · [拒答终态评分](P55_REFUSAL_TERMINATION.md)

```bash
python -m agent.assemble_development \
  --member tmp/trace-coverage-development/questions.json tmp/trace-coverage-development/labels.json \
  --member agent/eval/timing-percentile-questions.json agent/eval/timing-percentile-labels.json \
  --member agent/eval/wall-timing-questions.json agent/eval/wall-timing-labels.json \
  --output tmp/wall-timing-development
```
