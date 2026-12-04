# Profiler Trace 与历史计时的联合取证

用户在同一问题中分别指定一个 Profiler Trace 和一组 eager/Graph 历史计时时，Agent 分别读取 Trace 摘要和计时对照。计时可通过两条运行 ID 指定，也可通过已登记批次、形状和预热条件定位。Trace 返回所问的事件数或区间指标，计时返回所问时钟与分位数的历史比较。两侧各自保留引用；缺少任一侧的登记证据时，系统会指出缺失侧并停止联合回答。

| HTTP/SSE 开发对照 | 旧版符合预期 | 候选符合预期 |
| --- | ---: | ---: |
| 两类证据都齐全 | 0/4 | 4/4 |
| Trace 记录、Trace 指标或计时指标缺失 | 0/3 | 3/3 |
| 单查 Trace 与单查计时的对照 | 2/2 | 2/2 |

同一组历史证据用于旧版和候选对照。时间、单位和 eager 分母由原 CSV 复算，Trace 指标和原始 Trace 哈希从登记回执核对。候选的固定检索流程在七道联合题上与 HTTP 服务结果一致。Windows 与 WSL 汇总一致，篡改已封存答复会被重放检查拒绝。[旧版回执](p106-evidence/before.json) · [候选回执](p106-evidence/after.json)

在同一 Qwen3 32B 环境复测中文联合题。旧版调用模型三次，读取 Trace 摘要和运行列表后以缺证结束。候选补齐 `compare_runs`，从旧批 Trace 读取 639 个 kernel 事件，并另行从 P00 编码器 B1/S128 FP16 的历史数据复算 GPU Event P95。候选无需调用模型。两组证据属于不同的运行和计时口径。本轮使用公开开发题，GPU 采样增量为 0。[旧版真实模型回执](p106-evidence/live-before.json) · [候选真实环境回执](p106-evidence/live-after.json)

```bash
python agent/p106-evidence/probe.py --root tmp/release-data --output tmp/trace-timing-audit.json
```
