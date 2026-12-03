# 为两份 Trace 分别核对指定字段

同一问题为两份登记 Trace 指定不同字段时，Agent 现在按运行分别读取并核验数据。每项指标仍引用所属运行的摘要、kernel 列表和元数据。某一份摘要或指标缺失时，答复保留其余已核验内容，并把缺证回执绑定到具体运行和字段。需要推断加速的提问继续走通用诊断流程。

| 公开开发对照 | 旧版通过 | 候选通过 |
| --- | ---: | ---: |
| 中英文分别指定两份 Trace 的字段 | 0/2 | 2/2 |
| 两种缺证场景，保留可核验部分 | 0/2 | 2/2 |
| 四题的工具调用数 | 8 | 8 |
| 四题的模型生成数 | 11 | 0 |

旧版使用固定 Qwen3 32B 实跑。它在两道证据齐全的问题中返回了未请求的字段，在一份摘要缺失时只返回证据不足。候选直接核验登记回执。例如，要求第一份 Trace 给出 kernel 事件数、第二份给出 kernel 区间并集时，分别返回 639 个事件和 13,515.170 µs，引用与两个运行各自对应。摘要缺失的对照中保留另一份的事件数。[旧版汇总](p124-evidence/before.json) · [候选汇总](p124-evidence/after.json) · [真实模型回执](p124-evidence/before-receipts.json)

Windows 与 WSL 的对照汇总逐字节一致。四题均通过实际 HTTP/SSE、固定取证流程和登记证据复算。交换两份运行的指标、改动所缺字段，都会被离线回放拒绝。四题已加入 137 道公开开发题，沿用已用于开发的历史证据。独立命题可用的 73 条运行和六条官方文档事实保持一致。本轮未新增 GPU 计时采样或独立评审。[候选工具和服务回执](p124-evidence/after-receipts.json) · [独立命题资料包](p124-evidence/holdout-authoring.zip)

```powershell
python agent/p124-evidence/probe.py --root tmp/release-data --service --output tmp/distinct-trace-replay.json --raw-output tmp/distinct-trace-receipts.json
```
