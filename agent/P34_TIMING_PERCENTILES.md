# P34 GPU Event 分位数核验

旧版在明确询问 P95 时，可以接受同一批次的 P50 摘要并标记已回答。核验现在要求覆盖题目所请求的分位数。明确的 eager 与 Graph 计时比较支持 P95 单问和 P50/P95 合问。合问中的两个指标要求来自同一比较回执。相对变化使用该分位数的 eager 中位数为分母。[旧版重放](p34-evidence/baseline.json)

复算使用已有的 RTX 3090 登记数据。每个模式各取 3 个独立进程。先从每份 `raw.csv` 的 `gpu_ms` 列按最近秩计算 P95，再取同模式三个进程 P95 的中位数。相对变化使用未四舍五入的同分位数值。

| 批次与指标 | eager 进程中位数 | Graph 进程中位数 | 相对变化 |
| --- | ---: | ---: | ---: |
| P00 P50 | 2.7197 ms | 1.3097 ms | −51.8449% |
| P00 P95 | 3.9793 ms | 2.1658 ms | −45.5739% |
| Round 02 P95 | 4.4881 ms | 2.0378 ms | −54.5967% |

固定的 Qwen3 32B 分别实跑两条 P00 请求。P95 单问返回上表的 P95 与 6 份 P00 CSV 引用。合问返回两个分位数及各自分母。脚本另用真实证据重放了 5 道公开开发题，三道可回答题的数值和两道拒答题的状态都通过门槛。移除一个进程的 P95 后，系统取证两次、返回缺证，模型调用为 0。Windows 与 WSL 的重放摘要逐字节一致。Windows 和 Linux 各通过 143 项回归。[P95 实跑](p34-evidence/qwen-p95.json) · [合问实跑](p34-evidence/qwen-mixed.json) · [原始值复算与拒答重放](p34-evidence/replay.json)

## 复现与范围

按[交付入口](../deliveries/profiler-agent/REPRODUCE.md)准备证据库后，在仓库根运行 `python -m agent.percentile_probe --root tmp/release-data --output tmp/p34-replay.json`。P99 和墙钟 P95 控制题均返回缺证。结果覆盖登记的 GPU Event 计时比较。端到端、墙钟及 Profiler 区间数据各有自己的统计口径。候选配置已升级到评测器 v7，P34 五道题计入 89 道公开开发题。独立留出和人工语义复核仍待执行。[开发题集说明](EVAL_SPLIT.md) · [候选配置](p34-evidence/evaluation-config.json)
