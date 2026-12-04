# 双协议计时的固定工作流复测

固定工作流现在能在旧协议和 P00 分别查找登记配对，再按各自的 eager 分母复算计时。它与 Agent 共用配对规则、回执核验和部分应答规则。上一轮未通过的两道题，旧固定工作流均未查到任何登记数据。修订后，两种策略对每道题都取得相同的两条目录和两条比较回执，并输出相同的结论及缺证说明。

| 同一 Qwen3 32B 与 12 道公开题 | 整题通过 | 工具调用 | 模型调用 |
| --- | ---: | ---: | ---: |
| 上一轮固定工作流 | 10/12 | 35 | 12 |
| 本轮固定工作流 | 12/12 | 43 | 9 |
| 本轮 Agent | 12/12 | 43 | 6 |

补齐的是两道要求保留部分结果的题。一题保留两批 GPU Event P50，另一题保留两批同步墙钟 P95。两份答复都逐批注明 GPU Event P99 缺失。两题的生成次数为 0。本组公开题的整题得分相同，Agent 在本次运行的模型调用次数少三次。旧固定工作流的 10/12 保留在已发布记录中，用于对照补齐前的取证覆盖。[上一轮同题结果](P137_PROSE_SOURCE_SCOPE.md) · [本轮真实模型轨迹](p138-evidence/live/receipts.zip) · [逐题复算](p138-evidence/live-audit.json)

七个场景的离线复测包括完整应答、部分应答和缺证终态。两种策略各复算 25 条登记回执，固定工作流还逐题重放 Agent 的原始工具序列。目录截断或工具超时不会生成不完整的计时结论。离线校验拒绝了分母、缺失指标口径和回执位置三种篡改。真实模型对照的 24 个逐题结果和 86 条工具回执也已独立重算。Windows 和 WSL 的两份汇总逐字节一致。本轮新增 GPU 采样与独立盲评均为 0。[回执和故障核验](p138-evidence/parity-wsl.json)

```powershell
python agent/p138-evidence/probe.py --root tmp/release-data --output tmp/fixed-protocol-parity.json
python agent/p138-evidence/audit_live.py --root tmp/release-data --output tmp/fixed-protocol-live.json
```
