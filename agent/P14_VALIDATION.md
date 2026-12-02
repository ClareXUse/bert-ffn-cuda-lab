# 引用选择与服务过载复测

旧协议联合诊断曾遗漏展示公共预热的代码段。两段摘录有重叠，后读取的摘录同时含有 replay 和采样检查，覆盖了能显示公共预热先于 replay 的来源。现在优先保留同时覆盖两个预热阶段的摘录，并测试两种摘录返回顺序。修正后同时引用固定源码的第 117 行和第 143 行。[回归测试](tests/test_joint_evidence.py) · [逐题结果](p14-evidence/cells.jsonl)

同一 Qwen3 32B、同一套六道开发题上，发布策略的整题门槛和引用核对从 4/6 到 6/6，数值、单位、分母各项从 9/12 到 12/12。旧协议联合题的新增引用由这次修正直接取得。P00 encoder 单纯计时题也通过了复测，该题没有走联合取证流程，首轮的分母与引用错误仍作为模型波动记录。题目和评分规则未更改。独立题评审计数为 0。[P13 基线](../deliveries/profiler-agent/artifacts/policy-study/summary.json) · [本轮统计](p14-evidence/summary.json)

## 服务过载

在 Windows 上启动真实服务，用从 Git 和官方文档重建的证据库，经 HTTP 查询 PyTorch 2.7 文档。每档并发各做五轮，每轮同时访问健康接口。共发出 105 次文档查询，另有 2 次前置和恢复检查。

| 并发请求 | 成功 | HTTP 503 `tool_busy` |
| ---: | ---: | ---: |
| 1 | 5/5 | 0/5 |
| 4 | 20/20 | 0/20 |
| 16 | 20/80 | 60/80 |

每次成功均返回相同的文档引用。突发流量期间健康接口持续返回 200，过载结束后单次查询恢复到相同结果。最终一轮 4 并发成功请求的 P95 为 1.55 s，存在尾延迟波动，当前数据不足以归因。16 并发忙碌响应的 P95 为 31.9 ms。原始记录保存每次请求的状态与客户端延迟，P95 使用最近秩。该试验只覆盖单个回环服务的文档工具并发、护栏与恢复。模型并发吞吐、跨租户和长时间稳定性需要另行实测。[逐请求记录](p14-evidence/windows-loopback-tool-load.json)

另外一次打开 OpenTelemetry 的复跑中，47 个成功请求的服务端 P50 为 323.3 ms，工具调用跨度 P50 为 319.3 ms，版本解析与 BM25 检索合计 P50 为 8.0 ms。该轮最慢的成功请求耗时 673.2 ms，其中工具调用占 667.7 ms，已记录的两段检索合计占 14.5 ms。下一步可细分工具边界中的子进程启动、数据读取与序列化；现有跨度只定位了耗时所在的范围。[分阶段计时](p14-evidence/windows-loopback-phase-timing.json)

从[复现入口](../deliveries/profiler-agent/REPRODUCE.md)准备证据，启动独立服务后运行下列命令。评测命令使用相同题集及 `--arms agent_release`，输出均需要新路径。

```powershell
& $py -m agent.check_service_load --port 8765 --output tmp/release-tool-load.json
```

服务启动时可加 `--telemetry-file tmp/release-tool-spans.jsonl`。按 trace ID 对齐服务端请求、工具调用和检索跨度，分别计算各阶段的中位数。

Windows 和 WSL 各通过 88 项项目回归。负载观测可以对应相关岗位的 API、限流与故障恢复要求。独立诊断质量和实际部署容量仍待验收。[50 家岗位分析](https://github.com/ClareXUse/bert-ffn-home-bridge/blob/main/tasks/profiler-agent/market/ANALYSIS.md)
