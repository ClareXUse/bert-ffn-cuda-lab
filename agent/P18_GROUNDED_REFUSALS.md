# 拒答回执与 Profiler 区间核验

跨协议题现在查询题目指定的两组登记运行，再提交比较请求。真实工具返回 `config_conflict`，列出协议和源码提交不同。拒答记录保存有效参数和回执在轨迹中的位置。评测同时检查终态、工具名、参数和预期结果。单独的拒答文字、无效参数和重复请求都无法通过设有回执要求的题。

用新标注重算 P17 的原始输出，开启登记范围解析的结果从旧口径的 14/14 调整为 13/14。跨协议题缺少冲突回执。原始运行和旧报告保留，重打分没有重新运行模型。[P17 按新标注重算](p18-evidence/p17-rescored/summary.json)

## 开发集与回放

开发集扩到 23 道题、26 个题型和证据分组。新增五份不同运行的 Profiler 区间题、两道已登记运行无摘要的题，以及两道官方文档题。对比使用相同的 Qwen3 32B、工具接口、证据和预算，逐题轮换运行先后。[合并清单](p18-evidence/assembly.json) · [复算标注](p18-evidence/label-audit.json)

| 指标 | 仅登记范围解析 | 增加拒答和 Trace 路径 |
| --- | ---: | ---: |
| 确定性门槛 | 21/23 | 23/23 |
| 需要回执的拒答 | 3/4 | 4/4 |
| Profiler 数值与单位 | 10/10 | 10/10 |
| 工具调用 / 模型调用 | 38 / 38 | 38 / 25 |
| 输入 token | 80,384 | 52,423 |
| 单轮端到端 P50 / P95（秒） | 4.36 / 9.10 | 1.60 / 3.52 |

共运行 46 个评测单元。新策略取得跨协议冲突回执，旧策略仅到达拒答终态。另一处差异出现在 PyTorch 活动选择文档题，两种策略使用相同的文档路径，该差异记录为此次模型运行波动。拒答和明确范围的 Trace 都可按登记证据先调用工具，部分拒答无需生成模型文本。当前样本均为公开开发题，独立语义评审计数为 0。[逐题输出](p18-evidence/final/cells.jsonl) · [统计](p18-evidence/final/summary.json)

## 原始 Trace 与 HTTP 核验

逐份核对五个保存的 Chrome trace 与发布清单和元数据中的 SHA-256，从原始事件重新计算 kernel 数量、持续时间之和、区间并集及首尾 kernel 时间窗内空档。20 项结果均达到登记摘要的精度要求。Windows 和 WSL 的整数计数完全相同，浮点时长的差异小于 10⁻⁹ 微秒。数值和单位核验覆盖本批开发题指定的 10 项。区间并集只计一次重叠，窗口内空档本身无法确定原因，也不能单独作为端到端延迟。[Windows 原始 Trace 复算](p18-evidence/raw-trace-audit.json) · [WSL 复算](p18-evidence/raw-trace-audit-wsl.json)

在真实回环 HTTP 服务中重复跨协议冲突、Trace 数值和摘要缺失三个场景。六个任务均通过确定性核验，五次重叠启动保留任务并在后续重试完成。Windows 和 WSL 各通过 100 项项目回归。该验证覆盖新路径的服务接线与回执，长期容量和独立题集另行验收。[服务回放](p18-evidence/service/)

## 复现

按[交付入口](../deliveries/profiler-agent/REPRODUCE.md)准备环境和证据库，再按[开发集合并说明](EVAL_SPLIT.md)生成题目与标注。原始 Trace 审计需要保存的五份原文件，脚本检查哈希与大小后复算。

```powershell
& $py -m agent.audit_eval_numbers --root tmp/release-data --db tmp/release-data/evidence.sqlite --labels tmp/unified-development/labels.json --report tmp/registered-label-audit.json
& $py -m agent.audit_registered_traces --published reports/round02/3090-validation --raw-root <保存原始Trace的目录> --output tmp/registered-trace-audit.json
& $py -m agent.evaluate_answers --root tmp/release-data --db tmp/release-data/evidence.sqlite --corpus tmp/release-data/corpus.sqlite --questions tmp/unified-development/questions.json --labels tmp/unified-development/labels.json --output tmp/grounded-pairs --arms agent_scoped agent_grounded
```
