# 按口语中的轮次复算原生计时

原生计时支持 first round、second round、首轮和次轮等常用表达。系统将这些表达映射到原始 CSV 的轮次索引，并分别核对每组选定的时钟和分位数。用户可以直接提供批量大小和序列长度。若长写和 B/S 简写互相冲突，系统会放弃按该形状自动取数。

| 公开开发对照 | 旧版通过 | 候选通过 |
| --- | ---: | ---: |
| 指定首轮、次轮及混合时钟 | 0/3 | 3/3 |
| 中英文写出批量大小和序列长度 | 0/2 | 2/2 |
| 询问缺少记录的第三轮 | 0/1 | 1/1 |
| 六题的工具调用数 | 10 | 12 |
| 六题的模型调用数 | 4 | 0 |

旧版用固定 Qwen3 32B 实测。第三轮的问题返回了已有的两轮，单独询问次轮的问题也多返回一轮。候选按平台和轮次复算每轮 50 条已登记的原始采样。WSL 上 FP32 编码器批量 1、序列长度 128 的对照给出首轮 GPU Event P50 **3.2338 ms** 与次轮同步墙钟 P95 **5.3667 ms**。第三轮没有登记采样，答复为证据不足。[旧版回执](p125-evidence/before-receipts.json) · [候选工具和服务回执](p125-evidence/after-receipts.json)

Windows 和 WSL 的汇总逐字节一致。实际 HTTP/SSE 六题通过，12 条工具回执逐条对照登记数据复算。六题纳入公开开发集，总数为 143。题目沿用已用于开发的 FP32 数据，独立命题可用的证据目录不变。本轮新增 GPU 计时采样和独立评审均为 0。[复算汇总](p125-evidence/after.json) · [独立命题资料包](p125-evidence/holdout-authoring.zip)

```powershell
python agent/p125-evidence/probe.py --root tmp/release-data --service --output tmp/native-round-phrasing.json --raw-output tmp/native-round-phrasing-receipts.json
```
