# 固定证据流程的答案生成对照

留出评测的固定流程在有已核验候选时使用候选选择。取证仍由固定路线执行，模型只能选择要写入答案的已核验声明。文档 RAG、固定登记流程和 Agent 均使用同一发布配置中的模型、预算和语料。该设置减小答案格式失败对固定流程与 Agent 比较的影响。[候选配置](p53-evidence/evaluation-config.json)

P52 的 Trace 联合题已取得 Trace 和 PyTorch 文档。自由声明的 Trace 记录附带了不符合声明格式的字段。同一批次中的同步墙钟 P95 声明缺少时钟口径。使用两题与一条部分 Trace 题的原封存回执，已核验声明选择通过 3/3，自由声明通过 1/3。代码逐项确认两边使用的 5 条工具回执相同。

另取 P25 之后加入开发集的 40 道公开题。两个流程在同一次运行中轮换出场顺序，固定 Qwen3 32B 的版本、采样和预算。每种流程执行 50 次真实工具调用，逐题核对工具名、生效参数、来源与完整返回，均一致。40 道题与上述三题有两道重叠，两组结果独立列示。[逐题对照](p53-evidence/comparison.json) · [封存结果](p53-evidence/public-extension/result-manifest.json)

| 40 道公开题 | 自由声明 | 已核验声明选择 |
| --- | ---: | ---: |
| 确定性整题通过 | 32 / 40 | 40 / 40 |
| 预期拒答的门槛通过 | 16 / 16 | 16 / 16 |
| 模型调用 | 33 | 23 |
| 输入 token | 62,340 | 47,836 |
| 输出 token | 3,391 | 416 |
| 端到端 P50 / P95 | 3.37 s / 10.71 s | 0.82 s / 2.68 s |

八道题新增通过，四道涉及时钟及多个分位数，四道涉及 Trace 指标与文档说明。两种方式在一道无登记 P99 的题上都以格式错误结束并返回证据不足。该题依预期决策过门槛，仍在运行失败分类中保留。测时来自单机公开开发对照。

Windows 和 WSL 各通过 187 项测试，逐字节复算结果一致。当前正式留出配置经过 40 道合成题及 120 份结果的完整发布演练，无评分时阻止发布。独立留出题与人工评分均为零。[跨平台核验](p53-evidence/verification.json)

```powershell
python agent/p53-evidence/replay_comparator.py --output tmp/p53-fixed-comparison.json
python -m agent.release_preflight --root tmp/release-data --output tmp/p53-preflight
```
