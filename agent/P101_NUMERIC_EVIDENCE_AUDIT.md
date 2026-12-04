# 数值失败归类与回执追溯

发布审计现在分别统计漏报和已输出的数值、单位或分母错误。比较结果按批次、形状、预热、时钟和指标匹配。Profiler 按运行和字段匹配，原生基线还核对轮次、时钟和分位数。同口径的每个输出都参与检查，后续矛盾值也会阻止候选达标。现有逐题评分继续记录证据范围、缺失字段和拒答是否正确。

| 封存开发结果 | 重放结果数 | 数值目标 | 正确 | 漏报 | 同口径错报 |
| --- | ---: | ---: | ---: | ---: | ---: |
| P64 原生基线及 Profiler | 22 | 27 | 27 | 0 | 0 |
| P67 混合计时 | 8 | 30 | 30 | 0 | 0 |
| P79 工具与检索对照 | 30 | 15 | 12 | 3 | 0 |

P79 关闭代码检索后，一道代码与实验联合题漏掉三个计时目标。原有评分的数值、单位和分母三个通过率分子都下降了，新审计把原因定位为三个目标均未输出。另用测试夹具在同一个相对变化目标下注入第二个矛盾观测，同时改变显示值、单位和 eager 分母，三类错误均被识别。跨时钟、跨运行或跨轮次的值无法填补原目标。两组验证均未新增 GPU 采样，历史结果来自公开开发题。[P64 原始回执](p64-evidence/windows-receipts.zip) · [P67 原始回执](p67-evidence/windows-receipts.zip) · [P79 封存对照](p79-evidence/study) · [重新汇总](p101-evidence/public-numeric.json)

`--private-numeric-details` 将失败追溯写入审查端的单独文件。已输出的观测关联对应工具回执，漏报项列出该测量类型尝试过的工具回执供排查。明细附带冻结和结果清单哈希。可以按事件序号从封存 Trace 找到原始回执，再核对引用文件的哈希和内容。公开评测报告仍保留所有通过与失败结果。[发布审计复现说明](../deliveries/profiler-agent/REPRODUCE.md)

```bash
python agent/p101-evidence/replay.py --output tmp/p101-public-numeric.json
python -m unittest agent.tests.test_numeric_evidence_audit agent.tests.test_release_evaluation
```
