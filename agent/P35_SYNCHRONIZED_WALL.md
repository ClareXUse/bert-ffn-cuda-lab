# P35 同步墙钟与 GPU Event 的证据区分

登记的计时记录同时包含 `gpu_ms` 和 `wall_ms`。P35 接通后，Agent 可以回答同步墙钟 P50/P95，也可以在同一请求中分别核验 GPU Event 与同步墙钟。两种时钟的结果和分母仍按字段分别校验。P34 的历史墙钟控制题曾返回缺证。[P34 历史记录](https://github.com/ClareXUse/bert-ffn-cuda-lab/blob/b6f4907849e365c7d315138553b6ff784a5a50ab/agent/p34-evidence/replay.json)

两批登记进程的脚本提交及脚本 SHA-256 均已核对。两个采样实现都从记录起始 CUDA Event 前开始读墙钟，到结束 Event 同步返回为止。这样取得的是同步的一次基准调用延迟，包含调用与等待。端到端请求延迟需要另外记录请求完整边界。样本值从 `wall_ms` 列计算，每个进程先取最近秩分位数，再取同模式三个进程的中位数。[P00 采样代码](https://github.com/ClareXUse/bert-ffn-cuda-lab/blob/8aa38030e068600895bc1a8169f1ed8adbe0f7fb/scripts/round2_probe.py#L78-L83) · [Round 02 采样代码](https://github.com/ClareXUse/bert-ffn-cuda-lab/blob/abb33ed6bb5ffa594f0d9e2acd597cbbaef4818e/scripts/round2_probe.py#L156-L165)

| P00 条件与口径 | eager 进程中位数 | Graph 进程中位数 | 相对变化 |
| --- | ---: | ---: | ---: |
| GPU Event P50 | 2.7197 ms | 1.3097 ms | −51.8449% |
| 同步墙钟 P50 | 3.0501 ms | 1.3716 ms | −55.0296% |
| GPU Event P95 | 3.9793 ms | 2.1658 ms | −45.5739% |
| 同步墙钟 P95 | 4.2533 ms | 2.3807 ms | −44.0271% |

条件为完整编码器 B1/S128、FP16、100 次预热。真实 Qwen3 32B 实跑同步墙钟 P95 单问，以及 GPU Event P50 与同步墙钟 P95 合问。两个实跑各使用两次数据工具调用，引用同批次 6 份 CSV。合问来自同一比较回执，两个分母分别为 2.7197 ms 和 4.2533 ms。[墙钟单问](p35-evidence/qwen-wall.json) · [混合口径](p35-evidence/qwen-mixed.json)

Windows 与 WSL 对 4 道题的重放和原始值复算逐字节一致。注入 GPU Event 替代墙钟、合问只选一项、端到端请求和缺一个进程墙钟四种情况，均返回缺证。缺进程场景调用模型 0 次。Windows 和 Linux 各通过 145 项回归。[复算与控制题](p35-evidence/replay.json)

## 复现

按[交付入口](../deliveries/profiler-agent/REPRODUCE.md)准备索引和证据，再运行 `python -m agent.wall_timing_probe --root tmp/release-data --output tmp/p35-replay.json`。公开开发题累计 93 道，当前候选为评测器 v8。独立留出和人工语义复核仍待执行。[候选配置](p35-evidence/evaluation-config.json) · [开发题集说明](EVAL_SPLIT.md)
