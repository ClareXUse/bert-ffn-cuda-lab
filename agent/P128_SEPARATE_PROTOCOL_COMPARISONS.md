# 分别复算旧协议与 P00 的组内差异

同一问题可以要求旧协议和 P00 各自比较 eager 与 CUDA Graph。系统先检查两个批次的运行名单，并在每个批次内选择匹配的形状、精度、预热和模式。数值与引用按批次展示，相对变化各用该批次的 eager 为分母。所求条件在某个批次缺少配对时，答复会给出对应的目录查询回执。

| 开发对照与接口控制 | 旧版通过 | 候选通过 |
| --- | ---: | ---: |
| 分别复算两批的 GPU Event P50 或 P95 | 0/2 | 2/2 |
| 一批缺少所求配对 | 0/1 | 1/1 |
| 直接跨协议配对的冲突控制 | 1/1 | 1/1 |
| 四项的工具调用数 | 11 | 13 |
| 四项的模型调用数 | 8 | 0 |

旧版使用固定 Qwen3 32B。候选直接从登记证据复算。FP16 编码器 B1/S128、100 次预热的 P50 对照中，旧协议的 eager 和 Graph 为 **2.5733 ms** 和 **1.1602 ms**，相对变化为 **−54.9139%**。P00 的两项为 **2.7197 ms** 和 **1.3097 ms**，相对变化为 **−51.8449%**。各组的计算先取每个进程的 P50，再取该组进程的中位数。旧协议的额外 replay 预热及采样间写入，和 P00 的准备与执行路径限制，均保留在各组结果中。[旧版模型回执](p128-evidence/before-receipts.json) · [候选工具与服务回执](p128-evidence/after-receipts.json)

Windows 和 WSL 的四项 HTTP/SSE 汇总逐字节一致，13 条工具回执均从登记数据复算。离线回放拦截了修改分母和篡改缺证回执指向的副本。注入目录查询超时时，只报告无法核验。三道组内问题加入公开开发集，总数为 150。已登记的独立命题来源保持一致。本轮新增 GPU 采样和独立人工评分均为 0。[复算汇总](p128-evidence/after.json) · [独立命题包](p128-evidence/holdout-authoring.zip)

```powershell
python agent/p128-evidence/probe.py --root tmp/release-data --service --output tmp/separate-protocol-replay.json --raw-output tmp/separate-protocol-receipts.json
```
