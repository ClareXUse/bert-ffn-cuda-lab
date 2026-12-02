# 三种评测策略与独立审查流程

公开开发集保留 P22 的 60 道题。用同一个 Qwen3 32B、同一个资料库和相同预算，轮换运行文档 RAG、固定文档加数据流程及 Agent。前两种策略按原实现提供证据，固定流程支持登记计时和配置查询。它的代码与 Trace 能力范围见下文，比较结果只对应这些已实现的策略及公开题分布。

| 指标 | 文档 RAG | 固定流程 | Agent |
| --- | ---: | ---: | ---: |
| 确定性门槛 | 8/60 | 20/60 | 60/60 |
| Trace 与准确版本文档联合题 | 1/13 | 1/13 | 13/13 |
| 三源联合题 | 0/7 | 0/7 | 7/7 |
| 预期拒答通过 | 4/20 | 9/20 | 20/20 |
| 数值 / 单位 / 分母检查均通过的各项计数 | 0/42 / 0/42 / 0/42 | 21/42 / 21/42 / 21/42 | 42/42 / 42/42 / 42/42 |
| 工具 / 模型调用 | 60 / 79 | 110 / 118 | 135 / 49 |
| 输入 token | 122,828 | 236,414 | 121,354 |
| 单轮 P50 / P95（秒） | 1.45 / 47.56 | 6.61 / 28.37 | 2.26 / 5.79 |

测量使用 P22 运行时与评测配置 v3，按题轮换三种策略的执行顺序。180 个逐题单元已重新评分，并按哈希核对整批原始输出。固定流程会检索官方文档、已登记计时和运行配置，缺少源码与 Trace 摘要查询。因此三源和 Trace 联合题上的差异也反映可用证据范围。RAG 的 P50 最短，Agent 的 P95 最短。本批延迟来自同一 RTX 3090 上的顺序运行。[对照统计](p23-evidence/comparison.json) · [原始输出和清单](p23-evidence/public-study/)

## 冻结与复核

v4 运行留出题前重新核验两个题集、标注、交叉分组、评分口径和模型配置。运行前后比较输入字节和证据指纹。结果清单绑定运行说明、汇总，以及每个原始单元的哈希。再次打开已完成的运行会校验这批结果；人工复核时也会检查还没评分的单元。汇总按评审来源分别统计完整度、分歧和未评题数，支持只导出聚合结果。

用两道已公开的题演练冻结和恢复，回放该轮三种策略先前的六份真实模型输出。修改开发集的单个字节会在生成任何单元前被拒绝；修改一份尚未评分的结果也会被拒绝。未改动的结果清单可直接再次使用。这些演练只验证工具链，独立人工评分计数为 0。[演练记录](p23-evidence/rehearsal-summary.json)

审查端还可在冻结前生成私有的重合筛查报告。报告标记共享证据、分组、题目 ID 和较高的字符四元组相似度。测试用已知有重合的公开样本确认筛查会生成标记。跨语言改写、语义近似和证据可接受性仍由审查端判定。Windows 和 WSL 各通过 115 项回归。[候选配置](p23-evidence/evaluation-config.json) · [重建核验](p23-evidence/rebuild-audit.json)

## 审查端运行

按[交付入口](../deliveries/profiler-agent/REPRODUCE.md)准备资料库和固定模型，按[题集合并说明](EVAL_SPLIT.md)生成公开开发集。以下命令在审查端执行。示例中的 `$private` 指向审查端保管的目录，包含独立题目和标注的原文件。

```powershell
& $py -m agent.inspect_eval_overlap --dev-questions tmp/unified-development/questions.json --dev-labels tmp/unified-development/labels.json --reviewer-questions "$private/questions.json" --reviewer-labels "$private/labels.json" --output "$private/overlap.json"
& $py -m agent.eval_freeze freeze --dev-questions tmp/unified-development/questions.json --dev-labels tmp/unified-development/labels.json --holdout-questions "$private/questions.json" --holdout-labels "$private/labels.json" --config agent/p23-evidence/evaluation-config.json --rubric agent/eval/RUBRIC.md --manifest "$private/freeze.json"
& $py -m agent.evaluate_answers --root tmp/release-data --db tmp/release-data/evidence.sqlite --corpus tmp/release-data/corpus.sqlite --split holdout --questions "$private/questions.json" --labels "$private/labels.json" --dev-questions tmp/unified-development/questions.json --dev-labels tmp/unified-development/labels.json --rubric agent/eval/RUBRIC.md --manifest "$private/freeze.json" --output "$private/run" --arms rag workflow agent_trace_documents
& $py -m agent.review_evaluation --run "$private/run" --reviews "$private/reviewer-sheet.json" --summary-only --output "$private/review-summary.json"
```

人工评分文件通过 `run_sha256` 和逐题 `cell_sha256` 对应原始输出。每条评分填写 `case_id`、`arm`、引用支持、归因、完整度及注记，参照[冻结评分口径](eval/RUBRIC.md)。评分文件使用 reviewer、origin、run_sha256 和 grades 字段。逐题字段使用 case_id、arm、cell_sha256、citations_support、attribution、completeness 和 note。PowerShell 的 Get-FileHash 输出需转成小写后填入，按实际评审记录填写来源。独立人工审查、开发者自查及模型评分分别汇总。省略 `--reviews` 可在开始评分前核对每个策略的未评题数。计划中的 40 道独立留出题和人工语义结果仍待审查端提供。
