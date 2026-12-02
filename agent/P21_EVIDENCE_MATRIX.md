# 证据矩阵与指定运行比较

开发集由 23 道扩至 47 道，其中 7 道要求同时核对实验、源码和官方文档。新增题覆盖两种计时协议的所有已登记 W100 配对，以及四个此前未覆盖的 W10 缺少 Graph 组条件。另用六个真实工具可复查的拒答场景区分预热冲突、输入条件冲突、非计时记录和缺少登记记录。共使用 27 个题型或证据分组，保留共享来源的分组关系。

指定基线和处理组的 P50 问题可以直接调用比较工具。拒答绑定这两个运行 ID 和工具错误码；若比较成功，仍由模型从验证过的候选声明生成最终选择。缺少明确角色、与指定批次冲突或要求 P95 等其他指标时，保留常规模型流程。

## 公开开发对照

固定 Qwen3 32B、相同的 47 道题、证据库和预算，分别运行现有策略与加入指定运行比较的策略。94 份逐题输出已回放。数值审计从 7 个条件的 8,400 条原始计时样本复算进程 P50 和组级中位数，同时核对 10 项 Trace 目标、108 个引用来源标识和 37 组实际拒答工具参数。源码片段从绑定的 Git 对象重读，官方段落重新核对内容摘要。[标注审计](p21-evidence/label-audit.json) · [逐题对照](p21-evidence/comparison.json)

| 指标 | P20 策略 | 指定运行比较 |
| --- | ---: | ---: |
| 开发题通过 | 47/47 | 47/47 |
| 三源联合题通过 | 7/7 | 7/7 |
| 指定运行拒答通过 | 6/6 | 6/6 |
| 指定运行拒答调用工具 / 模型 | 6 / 12 | 6 / 0 |
| 全集调用工具 / 模型 | 111 / 51 | 111 / 39 |
| 全集输入 token | 124,927 | 101,335 |

在真实回环服务中验证两道指定运行拒答、两道三源联合题和一道指定运行成功比较。五个任务均经持久队列完成并核验，跨会话读取均为 404。成功比较使用一次真实注册工具调用和一次真实模型调用。Windows 和 WSL 各通过 111 项回归。[服务回执](p21-evidence/service-smoke.json)

跨平台重建的三个证据工作区再次得到同一评测候选配置与 11 个匹配回执。47 道题和故障用例均为公开开发样本。独立审查端的留出题和语义结论仍待验收。[候选配置](p21-evidence/evaluation-config.json) · [重建核对](p21-evidence/rebuild-audit.json)

## 复现

按[交付入口](../deliveries/profiler-agent/REPRODUCE.md)准备证据库，再按[开发集说明](EVAL_SPLIT.md)合并题目和标注。从 Git 对象复核代码时，使用包含原实验代码提交的仓库。两次测量的具体源码见[清单](p21-evidence/artifact-manifest.json)。

```powershell
& $py -m agent.audit_eval_matrix --root tmp/release-data --db tmp/release-data/evidence.sqlite --corpus tmp/release-data/corpus.sqlite --repo <原实验仓库> --questions tmp/unified-development/questions.json --labels tmp/unified-development/labels.json --output tmp/matrix-audit.json
& $py -m agent.evaluate_answers --root tmp/release-data --db tmp/release-data/evidence.sqlite --corpus tmp/release-data/corpus.sqlite --questions tmp/unified-development/questions.json --labels tmp/unified-development/labels.json --output tmp/bound-comparison --arms agent_docs_recovery agent_bound_comparisons
```
