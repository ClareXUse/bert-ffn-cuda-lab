# P11 开发集对照与迭代

在 Windows 使用固定 Qwen3 32B 实跑 **89 个配置与题目组合，共 11 道不同开发题**。首轮五种配置都通过 4/10。扩展文档事实和接入回执数字摘要后，定向复测出现改善。固定资料工作流完成 4/5，随后配对测试中自主 Agent 和先取证再自主补查的 Agent 都通过 4/6。两种 Agent 的得分持平，失败题不同。跨文档、源码与数值的联合题在两个配置上仍失败。

## 首轮

模型、PyTorch 2.7 语料、采样和工具预算保持一致。固定配置免去模型工具选择，仍使用同一证据处理和回答核验。题序轮转每题的配置顺序。延迟以单机墙钟计时，P95 为最近秩。样本较小，尤其不能用这些尾延迟推断并发服务的性能。

| 配置 | 确定性通过 | P50 / P95（秒） | 工具次数 | 输入 / 输出 token |
| --- | ---: | ---: | ---: | ---: |
| 文档 RAG | 4/10 | 1.67 / 9.25 | 10 | 12114 / 418 |
| 固定文档与实验工作流 | 4/10 | 13.89 / 57.48 | 14 | 29131 / 6031 |
| Agent | 4/10 | 13.58 / 59.92 | 18 | 76108 / 5028 |
| Agent 关闭代码工具 | 4/10 | 13.66 / 56.33 | 17 | 68213 / 4244 |
| Agent 开启审阅案例提示 | 4/10 | 10.26 / 68.77 | 20 | 76885 / 5871 |

五种配置都在 3 道应拒答题上给出正确状态，三个数值题均未形成通过的最终答案。两道标注文档题上，首轮三条基线的返回候选 Recall@5 都为 1.0，MRR 分别为 1.0、1.0 和 0.75。候选命中后仍会因结论类型、引用或格式失败。代码和案例提示在这一轮未改善整题得分。[首轮逐题结果](p11-evidence/original/)

## 定向修正

原有文档契约只登记了 CUDA Graph 机制。Profiler 导出题取得证据后仍无法提交合法主张。增加 Profiler 导出、形状采集和活动过滤三个文档事实卡，分别校验官方快照、锚点和段落摘要。对于对照计时，引入由回执生成两组 P50、相对差异和 eager 分母的摘要。比较范围与证据仍在控制器内复核。只要求实验来源的题，可保留已核对的数值摘要，并记录省去的额外无证据协议陈述。

| 试验 | 结果 |
| --- | --- |
| 修正后五题定向复测 | RAG 2/5，固定工作流 4/5，自主 Agent 1/5。固定工作流完成两道完整数值题。 |
| BM25、RRF、RRF 加重排 | 各 2/4。三道文档相关题中，只有 Graph 机制题在三个配置都返回真实文档候选。该题 RRF 的首个相关候选排名最高，重排增加单次检索时间。 |
| 六题同配置配对 | 自主 Agent 4/6，先取证后自主补查 4/6。后者完成 Profiler 导出题并降低总输入 token，旧协议数值题退化，P50 从 17.56 秒变为 24.14 秒。 |

联合题上的模型仍会停留在数值线索，或输出未通过结构和证据核对的结论。先取证与重排保留为评测配置。现有结果没有支持启用为默认策略。[定向复测](p11-evidence/repair/) · [检索消融](p11-evidence/hybrid/) · [取证策略对照](p11-evidence/guided/)

## 数值标注与证据

初版开发标注以居中两点平均作为偶数样本 P50，与项目发布的最近秩口径不一致。对三种数值条件，从 18 份原始 CSV 共 3,600 条采样重新计算。保留初版标签，对原有模型结果离线重评分，发布两套分数。首轮通过数不变。定向复测中的旧批次 FFN 在修正后由失败变为通过。评测入口现在会在执行前拒绝与登记采样不一致的数值标注。[口径审计](p11-evidence/development-target-audit.json)

每份发布记录包含逐题得分、已核对回答和引用、数值回执、脱敏失败步骤以及本地完整记录的 SHA256。第三方原文与自由文本参数只发布摘要或哈希。候选 Recall@5/MRR 在去重后的前五个已返回文档候选上计算。确定性门槛验证状态、引用身份、登记事实和预期数值。语义支持和归因评分通过单独评审记录接入。目前独立评审为 0，计划中的 60 个开发题与 40 个独立留出题仍待补齐。

## 执行与核对

按 [P09](P09_SERVICE.md) 的独立环境安装依赖并准备只读索引与本地模型。在仓库根运行：

```powershell
& $profilerPy -m agent.evaluate_answers --root tmp/evidence --db tmp/evidence.sqlite --corpus tmp/corpus.sqlite --questions agent/eval/development-questions.json --labels agent/eval/development-labels-v2.json --output tmp/p11-development --arms rag workflow agent agent_no_code agent_case_memory
& $profilerPy -m agent.publish_development_eval --run tmp/p11-development --labels agent/eval/development-labels-v2.json --output tmp/p11-public
```

对历史结果，首轮代码为 `6104a93561f2f13a543a5e7bf755788a4e312cac`，修正与重排对照为 `b57cdae`，先取证配对为 `2a5b32d34beca260bbd4e4c794e6647c75f17466`。每组记录的 configuration.json 保存运行代码和索引指纹。混合检索在 WSL CPU 环境使用相同的已固定语料、向量文件和模型。启动参数通过本地 JSON 数组传入，包含 Python 解释器、`-m agent.hybrid_documents`、`--corpus`、`--vectors` 和 `--models`。

独立审查端可先执行 `agent.evaluate_answers --write-config` 生成运行配置，再按[冻结说明](EVAL_SPLIT.md)冻结题目、标签、配置和口径。评测使用 `--split holdout --manifest ... --rubric ...` 核验冻结。人工和模型评审通过 `agent.review_evaluation` 绑定每个逐题结果哈希并分别汇总。
