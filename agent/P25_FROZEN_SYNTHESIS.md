# 固定证据下的答案生成对照

同一批回执上，原声明方式通过 56/60，外层 JSON 约束通过 57/60，已核验声明选择通过 60/60。三组都通过了 20 道预期拒答。外层约束限制返回结构，引用、批次、运行标识和数值仍由声明核验处理。候选方式依据工具回执生成声明，模型负责选择与问题相关的项目，渲染器只输出已验证的内容。

RTX 3090 上固定 Qwen3 32B、Ollama 0.23.0、采样参数和 60 道公开题。每题轮换三种方式的执行顺序，逐项对比原回执的工具名、生效参数及完整返回数据。每组回放 134 条回执，共封存 180 个真实模型逐题单元。回放期间不访问实时工具；下表的调用数和 token 来自模型阶段。

| 指标 | 原声明 | 外层 JSON 约束 | 已核验声明选择 |
| --- | ---: | ---: | ---: |
| 确定性门槛 | 56/60 | 57/60 | 60/60 |
| 预期拒答 | 20/20 | 20/20 | 20/20 |
| 可答题的全部标注证据组 | 40/40 | 40/40 | 40/40 |
| 模型调用 | 80 | 76 | 61 |
| 输入 token | 170,878 | 154,277 | 127,402 |
| 输出 token | 9,259 | 7,595 | 939 |

对照原声明方式，已核验声明选择多通过 4 道，新增失败 0 道。成功解析候选选择 38 次。例如 P00 的预热与采样顺序题，模型直接生成声明时未通过核验，工具回执里已有两份匹配的运行配置和登记源码，候选方式使用这些材料生成并核验声明后通过。[逐题变化与失败分类](p25-evidence/comparison.json)

P24 原声明基线为 53/60，本轮回放原声明基线为 56/60。两轮首条模型消息逐字相同的有 54/60。同一配置下仍观察到模型输出差异，因此以本轮同批对照作为三种方式的比较口径。预检时给完整声明 schema 的两次请求组分别出现连接中断和超时，最终仅约束外层 JSON，继续用 Pydantic 校验声明字段。[预检故障](p25-evidence/full-schema-preflight.json) · [Ollama 结构化输出文档](https://docs.ollama.com/capabilities/structured-outputs)

该对照衡量公开开发题上的证据使用和输出约束效果。独立留出题、人工语义复核及多设备验收仍待完成。现有服务默认路径继续使用此前的 Agent 策略。

## 复现

Windows 和 WSL 各通过 120 项回归，分别复算 180 个逐题单元并核对每组的 134 条回执，审计文件逐字节一致。已从发布资料重建题目和标签，两项哈希均与运行记录一致。[原始模型输出](p25-evidence/study/) · [发布文件清单](p25-evidence/artifact-manifest.json)

按[交付入口](../deliveries/profiler-agent/REPRODUCE.md)准备证据库、运行环境和模型，按[题集合并说明](EVAL_SPLIT.md)组装公开题。将 P24 的 run.json、summary.json、result-manifest.json 和 receipts.zip 解出的文件放在同一个回执目录。运行命令中的工作目录路径可替换为本地准备结果。[P24 原始回执](p24-evidence/study/)

```powershell
& $py -m agent.evaluate_answers --root tmp/release-data --db tmp/release-data/evidence.sqlite --corpus tmp/release-data/corpus.sqlite --questions tmp/unified-development/questions.json --labels tmp/unified-development/labels.json --output tmp/frozen-synthesis --replay-receipts tmp/p24-reference --arms workflow_registered workflow_registered_schema workflow_registered_candidates
& $py -m agent.audit_frozen_synthesis --run tmp/frozen-synthesis --reference tmp/p24-reference --questions tmp/unified-development/questions.json --labels tmp/unified-development/labels.json --output tmp/frozen-synthesis-audit.json
```
