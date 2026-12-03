# 改写问法与计时口径复测

从已发布开发题选出十二道改写问法，沿用原题的证据、数值和分母标注。除现有评分外，复测检查回答的指标集合是否与题面一致。固定 Qwen3 32B 和任务预算后，旧版通过 5/12，候选版通过 12/12。旧版的两道题虽通过原有评分，但额外输出了题面未要求的时钟与分位数组合。

| 改写场景 | 候选行为 |
| --- | --- |
| 括号、斜杠和逗号分开两种计时 | 将 GPU Event P50 与同步墙钟 P95 分别绑定到自己的统计口径和 eager 分母。 |
| 中文写法「GPU 事件计时」 | 识别设备事件时钟，保留它与同步墙钟的区别。 |
| 明确忽略同步墙钟，或明确要求两种时钟使用同一分位数 | 保留题面指定的口径和分位数。 |
| 旧协议和 P00 分别比较，某项指标未登记 | 各自配对并核对分母。部分结果只包含已登记的对应字段，并指明未登记的 P99。 |
| 两种时钟和多个分位数均出现，题面没有说明对应关系 | 请求澄清，任务在调用工具或模型之前结束。 |

两版真实模型改写测试共 24 个逐题结果、49 条工具回执，均已回源核对。候选版另通过五个语法边界检查。用实际 HTTP/SSE 和便携回执验证了澄清场景，离线核验拒绝将澄清结果套到口径已经明确的题目上。P139 的 153 份公开开发结果也在本轮实现下离线重算，原有评分与 315 条工具回执均一致。改写题来自公开开发题，本轮新增 GPU 性能采样与独立盲评均为 0。[旧版逐题结果](p140-evidence/before.zip) · [候选逐题结果](p140-evidence/candidate.zip) · [候选复算](p140-evidence/candidate-summary.json) · [边界核验](p140-evidence/controls-wsl.json)

```powershell
python agent/p140-evidence/probe.py --root tmp/release-data --prepared tmp/release-preflight --replay agent/p140-evidence/candidate.zip --output tmp/clock-wording-candidate.json
python agent/p140-evidence/audit.py --root tmp/release-data --prepared tmp/release-preflight --output tmp/clock-wording-controls.json
```
