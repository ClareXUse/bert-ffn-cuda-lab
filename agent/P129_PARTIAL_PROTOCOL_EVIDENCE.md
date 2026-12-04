# 部分计时证据的组内对照

用户明确要求保留可核验结果时，Agent 会分别查询旧协议与 P00。每个有完整配对的批次使用自己的 eager 分母。答复把缺少配对和缺少计时指标分别指向原始工具回执。需要完整对照的请求仍在任一批次缺配对时返回证据不足。目录查询超时、列表截断或配对查询超时也返回证据不足，并保留故障轨迹。

| 使用已登记的 3090 数据复测 | 结果 |
| --- | --- |
| FP32 FFN B1/S128、100 次预热，允许部分结果 | 旧协议 GPU Event P50 为 eager 0.1229 ms、Graph 0.1208 ms，相对变化 −1.6667%。单独记录 P00 无匹配运行。 |
| FP16 编码器 B1/S128、100 次预热，同时问 GPU Event P50 和 P99 | 给出两批各自的 P50，并分别记录 P99 未登记。 |
| 同条件下用中文询问同步墙钟 P95 和 GPU Event P99 | 给出两批的墙钟 P95，缺证记录仍指向 GPU Event P99。 |
| 严格要求两批完整对照，或仅要求两批均缺失的 GPU Event P99 | 返回证据不足，保存对应批次及指标的缺证回执。 |

在上一版 `67def60` 运行同一个允许部分回答的 FFN 问题时，系统查询了两批目录并返回证据不足，没有输出旧协议数值。候选版只多一次组内复算就能返回该批结果。五个问题走过实际 HTTP/SSE，并从登记数据复核全部 17 条工具回执。回放拦截了被改写的回执位置或计时口径，评测预检拦截了将缺失 P99 错标成墙钟指标的标签。公开开发集增加三道题，合计 153 道。[原版回执](p129-evidence/before-receipts.json) · [候选回执](p129-evidence/after-receipts.json) · [验证汇总](p129-evidence/after.json)

本轮使用已登记的历史数据。新增 GPU 采样、模型生成和独立人工评分均为 0。这个开发场景验证了缺证处理和批次隔离，独立诊断准确率仍由封存题和盲评决定。

```powershell
python agent/p129-evidence/probe.py --root tmp/release-data --service --output tmp/partial-protocol-replay.json --raw-output tmp/partial-protocol-receipts.json
```
