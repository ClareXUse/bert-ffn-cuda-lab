# 预期拒答的完成终态评分

评分 v22 要求预期拒答以「证据不足」正常结束。模型格式错误、超时和预算耗尽等终态即使显示同样的保底文案，也会记为失败。报告同时给出仅按显示状态得到的比例，以及阻止通过的终态。原有证据回执核验继续生效，人工评审负责判断拒答理由是否支持题意。[评分口径](eval/RUBRIC.md)

四批封存开发结果共复算 100 份。旧规则在同一道未登记 P99 的题上，将两个格式故障算作成功拒答。严格口径下，两份结果均计为失败，其他封存结果的整题判断一致。原文件保留各自的记分版本。[逐批复算](p55-evidence/rescore.json)

| P53 的 40 道公开题 | 原口径通过 | 严格口径通过 |
| --- | ---: | ---: |
| 固定流程自由声明 | 32 / 40 | 31 / 40 |
| 固定流程选择已核验声明 | 40 / 40 | 39 / 40 |

在当前实现上重跑未登记 GPU Event P99 和端到端请求 P95。固定流程与 Agent 的四份应答都正常结束、带有可重放的比较回执，通过严格评分，模型调用为零。另验证两位评审一致认可保底文案时，确定性终态失败仍保留在成对分母并计失败。[当前真实工具回执](p55-evidence/strict-development/result-manifest.json)

Windows 和 WSL 各通过 193 项测试，公开复算及 120 份合成发布演练逐字节一致。本轮独立留出和人工评分均为零。[跨平台核验](p55-evidence/verification.json)

```powershell
python agent/p55-evidence/rescore_refusals.py --output tmp/p55-refusal-rescore.json
python -m unittest agent.tests.test_refusal_termination_score agent.tests.test_release_evaluation
```
