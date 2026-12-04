# 中英文分位数问法与缺证边界

Agent 现在识别 “95th percentile”“第 95 百分位”“第９５百分位”和小数形式 `P99.9`。指定两条运行比较时，用户可以省略工具来源参数。两种时钟仍各自核对分位数，用户询问 E2E 请求延迟时，缺证说明与可回答的 GPU Event 或同步墙钟结果各自绑定同一张比较回执。

| HTTP/SSE 开发对照 | 旧版通过 | 候选通过 |
| --- | ---: | ---: |
| 8 道新增问法 | 0/8 | 8/8 |
| 3 道原有简写和混合问法 | 3/3 | 3/3 |

对照使用同一登记的 RTX 3090 P00 编码器 B1/S128 FP16 条件与同一个回环模型替身。所有返回的计时值、单位和相对变化的 eager 分母从原 CSV 独立复算。旧版将 `P99.9` 的缺证写成 `P99`，候选保留精确的请求，并在混合请求中只输出有记录的指标。Windows 与 WSL 的汇总字节一致。[修改前回执](p105-evidence/before.json) · [修改后回执](p105-evidence/after.json)

另以实际 Qwen3 32B 运行三道重点题。双时钟题正确给出 GPU Event P50 和同步墙钟 P95，调用模型一次。单问 P99.9 时从原回执说明缺证，同问 GPU Event P50 与 E2E 请求延迟 P99.9 时返回部分答案。这两道由已核验回执直接回答。三道题都来自公开开发对照，本轮没有新增 GPU 采样。[真实模型回执](p105-evidence/live-qwen.json)

```bash
python agent/p105-evidence/probe.py --root tmp/release-data --output tmp/percentile-requests.json
```

在本机已运行登记模型时，加 `--live-model-port 11434` 和重复的 `--case` 参数，可复测指定题。[评测与复现入口](../deliveries/profiler-agent/REPRODUCE.md)
