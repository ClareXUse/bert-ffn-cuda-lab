# 开发集覆盖与配对评测

四套历史开发题合计 11 道不同题。此次新增三个问题，覆盖旧协议下完整编码器的批量 1、序列 512 数值比较，指定 10 次预热时缺少 Graph 的 FFN 组，以及形状相同但协议不同的两个编码器组。组合后共有 14 道题和 21 个题型、实验族及文档分组。评测输入仍是公开开发题。

新增的数值题用六个注册进程的 1,200 条历史 CUDA Event 采样复算。先按最近秩求每进程 P50，再取每组进程 P50 的中位数。eager 为 9.9256 ms，Graph 为 9.4700 ms，相对差异为 −4.5910%，分母是 eager。10 次预热的 FFN 组只有三个 eager 进程。跨协议的示例工具调用返回 `config_conflict`。完整开发集的数值标签覆盖 24 个进程、4,800 条已有采样，复算无差异。[三个新增问题](eval/expanded-questions.json) · [标注与审核口径](eval/expanded-labels-v2.json) · [原始数值审计](p16-evidence/raw-target-audit.json)

合并程序只折叠内容完全一致的同 ID 题目和标注。遇到同一 ID 的内容冲突，或不同 ID 的规范化题面相同时停止。按冻结说明给出的成员生成合并件，可对照题目、标签和各成员的哈希。独立留出仍由审查端另行保管。[合并与冻结流程](EVAL_SPLIT.md) · [成员和摘要](p16-evidence/assembly.json)

## 结果

以固定的 Qwen3 32B、证据库与预算进行 28 次真实运行，逐题轮换两种策略的先后顺序。

| 指标 | 固定工作流 | Agent 发布策略 |
| --- | ---: | ---: |
| 整题确定性门槛 | 9/14 | 10/14 |
| 预期拒答 | 5/5 | 5/5 |
| 数值、单位、分母各项 | 6/15 | 9/15 |
| 工具调用 / 模型调用 | 21 / 26 | 35 / 40 |
| 输入 token | 46,447 | 89,353 |
| 端到端 P50 / P95（秒） | 10.69 / 56.29 | 9.68 / 49.89 |

Agent 在旧协议三源联合题和 P00 单层 FFN 数值题通过，固定工作流在这两题失败。P00 编码器数值题则由固定工作流通过，Agent 生成的额外引用与分母字段未过核验。本次两种策略均未答出新增大编码器的数值。Agent 给精确用例键误加了 FP16 后缀，固定工作流取得正确比较回执后未能生成合法终态。另两个协议解释题两种策略都失败。Agent 的两个新增拒答分别取到了 Graph 组缺失和跨协议冲突的工具结果；固定工作流未在跨协议题发起比较，拒答门槛只记终态。[逐题输出和回放](p16-evidence/cells.jsonl) · [完整统计](p16-evidence/summary.json)

两种策略各有一轮，输入 token 与工具成本都随实际路径变化。延迟分位数按同一批单机运行的全部终态计算，P95 使用最近秩。当前独立语义评审计数为 0。

## 复现

按[交付入口](../deliveries/profiler-agent/REPRODUCE.md)重建证据并安装固定依赖，按[冻结流程](EVAL_SPLIT.md)生成 `tmp/unified-development`。下面的命令从仓库根运行。

```powershell
& $py -m agent.audit_eval_numbers --root tmp/release-data --db tmp/release-data/evidence.sqlite --labels tmp/unified-development/labels.json --report tmp/development-number-audit.json
& $py -m agent.evaluate_answers --root tmp/release-data --db tmp/release-data/evidence.sqlite --corpus tmp/release-data/corpus.sqlite --questions tmp/unified-development/questions.json --labels tmp/unified-development/labels.json --output tmp/development-pairs --arms workflow agent_release
```

同一固定 Qwen3 32B、证据库和预算分别运行固定工作流与发布策略。各题的执行顺序轮换。开发集确定性门槛按结果、引用、数值及登记事实计算，语义审查需另行记录。
