# 原生基线的轮次、时钟与平台核验

Windows 与 WSL 原生基线的 10 道公开对照从 4 道通过增至 10 道通过。新版按每个请求分别核对轮次、时钟、分位数、单位和运行 ID，数值从登记 CSV 每轮 50 条采样以最近秩复算。模型端点可用及断开时，候选版的 10 个回答和引用一致。[逐题原始回执](p64-evidence/windows-receipts.zip)

| 条件 | 严格范围通过 | 模型调用 |
| --- | ---: | ---: |
| 旧版，固定 Qwen3 32B | 4/10 | 9 |
| 新版，固定模型端点可用 | 10/10 | 0 |
| 新版，模型端点断开 | 10/10 | 0 |

四道组合请求曾返回未要求的轮次或时钟。新版把每组指标与该组轮次绑定。Windows FP32 encoder B1/S128 的示例只给出首轮 GPU Event P50 **4.4769 ms** 和次轮同步墙钟 P95 **5.7912 ms**。两道平台与运行 ID 冲突题返回证据不足，WSL 未登记 P99 的拒答及三个有效对照均通过。整个尝试使用两个相同的登记工具回执。[工具与状态核验](p64-evidence/artifact-manifest.json)

明确的单批次计时答复只使用已核验回执。评测新增对精确原生字段的检查，任何多报或跨运行字段都会阻止整题通过。公开开发包收录这 10 道题及此前已公开演示的两道原生 Profiler 题，共 **112 道**。原生 6 个物理证据组中有 4 个计入开发覆盖。冻结演练用两份 FP32 文件中的不同输入形状造题，两次均被拒绝。使用对应 FP16 文件的两次合成对照通过了分组检查。独立命题和人工评分有各自的验收口径。[公开题目](eval/native-baseline-questions.json) · [标签](eval/native-baseline-labels.json) · [隔离规则](P48_HOLDOUT_EVIDENCE_ISOLATION.md)

```powershell
python -m agent.native_timing_probe --root <prepared-evidence> --output tmp/native-timing.json
```

可加 `--with-model` 使用已经运行的固定 Ollama 端点。可用 `--workdir <baseline-checkout> --with-model --observe` 保存旧版结果。Linux CI 从登记发布重新构建证据，在断开的模型端点下执行相同的 HTTP/SSE 探测。测试复算的是历史采样。

开发包扩容后，P53 回放按封存清单选择原来的 40 道题。加上两组后续回放，P53 至 P55 三份复算报告均与已发布版本一致。
