# Trace 与官方文档联合核验

公开开发集达到 60 道，涉及 32 个题型或证据分组。新增 13 道题。十道完整证据题复用五份已登记 Trace，分别询问活动类别、导出范围或形状采集开销。另外三道要求判断缺少 Trace 摘要或指定版本文档时能否完整回答。现有的纯 Trace 题和联合题共享相应实验分组。

系统先查指定运行，再查同一请求的准确文档版本。答复中的数值只来自该运行，文档事实必须由检索返回的已校验段落支持。任一来源缺失时保存对应工具回执，并指出缺的是运行、摘要或版本。两项证据均齐备时，模型从已核验的声明中选择与问题对应的结果。需要多个文档事实或版本冲突的请求沿用普通流程。

## 对照结果

两轮使用相同 Qwen3 32B、证据库、60 道题和预算。保存并复算 120 个逐题单元。基线在六道联合题中未生成可核验的完整答复，在另一道题中跳过了指定版本的文档检查。[逐题结果](p22-evidence/comparison.json)

| 指标 | P21 策略 | Trace 与文档联合核验 |
| --- | ---: | ---: |
| 全集通过 | 53/60 | 60/60 |
| 新增联合题通过 | 6/13 | 13/13 |
| 原有开发题回归 | 47/47 | 47/47 |
| 新增题工具 / 模型调用 | 20 / 46 | 24 / 10 |
| 全集输入 token | 202,372 | 121,489 |

标注审计核对 8,400 条原始计时样本、108 个来源标识及 40 组实际拒答参数。Windows 和 WSL 的审计文件逐字节一致。联合题复用此前五份原始 Trace 的已复算指标，共 30 个标签使用位置，对应 10 组不同的运行和指标组合。[标注审计](p22-evidence/label-audit.json) · [五份原始 Trace 的复算](p18-evidence/raw-trace-audit.json) · [标签对应核对](p22-evidence/raw-trace-linkage.json)

真实 HTTP 服务验证活动、导出以及形状三个联合回答，以及两个缺证据拒答。五个任务均通过、跨会话读取均返回 404。三个回答各进行两次工具调用和一次模型调用；两个拒答由证据回执直接给出。Windows 和 WSL 各通过 113 项回归。[服务回执](p22-evidence/service-smoke.json)

跨平台三处重建再次得到同一评测候选配置和 11 个匹配工具回执。60 道题均已公开，结果用于开发验收。计划中的 40 道独立留出题及人工语义评审仍待独立审查端提供并冻结。[评测候选配置](p22-evidence/evaluation-config.json) · [重建复核](p22-evidence/rebuild-audit.json)

## 复现

按[交付入口](../deliveries/profiler-agent/REPRODUCE.md)准备证据库和模型，按[题集合并说明](EVAL_SPLIT.md)组装公开开发题。两次测量的源码和资料摘要见[发布清单](p22-evidence/artifact-manifest.json)。

```powershell
& $py -m agent.evaluate_answers --root tmp/release-data --db tmp/release-data/evidence.sqlite --corpus tmp/release-data/corpus.sqlite --questions tmp/unified-development/questions.json --labels tmp/unified-development/labels.json --output tmp/trace-doc-pairs --arms agent_bound_comparisons agent_trace_documents
& $py -m agent.audit_eval_matrix --root tmp/release-data --db tmp/release-data/evidence.sqlite --corpus tmp/release-data/corpus.sqlite --repo <原实验仓库> --questions tmp/unified-development/questions.json --labels tmp/unified-development/labels.json --output tmp/trace-doc-audit.json
```
