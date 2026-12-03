# 常用批次名与 RTX 3090 计时数据定位

对明确的 eager 与 CUDA Graph 计时请求，Agent 可以识别 P00、旧协议和 Round 02，并将工具查询限制在相应批次。问题里的批次与提交参数冲突时，会在查询前指出冲突。只指定 RTX 3090 和完整实验条件时，系统先查两个已登记批次。同条件有两套记录时返回批次选项，只有一套匹配时复算计时差异。

| 公开开发与接口对照 | 旧版通过 | 候选通过 |
| --- | ---: | ---: |
| 英文 P00 与中文旧协议 | 0/2 | 2/2 |
| 口头批次名与提交参数冲突 | 0/1 | 1/1 |
| 仅指定设备时的两批匹配、单批匹配 | 0/2 | 2/2 |
| 五项的工具调用数 | 10 | 9 |
| 五项的模型调用数 | 16 | 2 |

旧版与候选使用同一固定 Qwen3 32B 和同一份登记资料。P00 和旧协议各用一次模型选择已验证陈述。同样的 FP16 编码器 B1/S128、100 次预热条件在两个批次均有登记。系统列出批次后保留现场证据，由用户决定比较口径。FP32 FFN B1/S128 的同类请求只有旧协议符合条件，复算得到 eager P50 **0.1229 ms** 和 Graph P50 **0.1208 ms**，以 eager 为分母的相对变化为 **−1.6667%**。旧协议的预热和采样限制随结论保留。[真实模型旧版回执](p126-evidence/before-receipts.json) · [真实模型候选回执](p126-evidence/live-after-receipts.json)

Windows 和 WSL 的五项 HTTP/SSE 对照汇总一致。替身只负责候选陈述选择，工具直接读取登记资料。截断名单或注入工具超时时，系统停止自动选择批次。替换缺证回执中的批次标识会被离线重放拦截。四道不同问题纳入公开开发集，总数增至 147。使用相同题面的第五项保留为接口冲突测试。独立命题可用的登记范围保持一致。本轮新增 GPU 采样和独立评审均为 0。[对照汇总](p126-evidence/after.json) · [HTTP 及证据回执](p126-evidence/after-receipts.json) · [独立命题资料包](p126-evidence/holdout-authoring.zip)

```powershell
python agent/p126-evidence/probe.py --root tmp/release-data --service --output tmp/batch-alias-replay.json --raw-output tmp/batch-alias-receipts.json
python agent/p126-evidence/probe.py --root tmp/release-data --live --output tmp/batch-alias-live.json
```
