# Trace 指标问法与缺证对照

上一版依赖显式的取数动词。用户只写运行编号和指标时，工具链可能遗漏缺证检查。它也会把「解释如何测量」和「这个指标的定义」误当成取数。本轮识别带问号的纯指标短句，包括中英文混写、指标列表和明确的 DRAM/HBM throughput。询问测量方法、定义或明确排除指标时，沿用常规回答路径。缺证结论仍以工具回执为准。

| 对照 | 上一版 | 本轮 |
| --- | ---: | ---: |
| 指标短问、缩写、混写及多指标请求 | 0/9 | 9/9 |
| 定义、方法、能力询问、明确排除及其他负例 | 7/9 | 9/9 |

逐条比较旧 93 道公开题的取数字段，识别结果一致。Windows 和 WSL 各通过 164 项测试，缺证评分归档与 P44 逐字节一致。本轮预检在两端核对了 98 道公开题、16 个指定缺证目标、44 个 Trace 数值目标和 11 个代表性工具回执。[18 条对照](p45-evidence/routing-controls.json) · [预检](p45-evidence/preflight.json) · [跨平台核验](p45-evidence/verification.json)

Windows 上用已登记的 RTX 3090 Trace 跑了 5 道新增公开题，全部通过确定性评分。4 道缺证题各使用一次 `summarize_trace`。其中一道同时核对端到端 P95 与峰值显存。带明确排除条件的计数题经过 Qwen3 32B 一次生成，回执中是 639 个 Kernel 事件，回答没有给出 SM 占用率。计数答复同时包含了登记摘要的其他字段，仍可收紧回答范围。[公开试题](eval/trace-phrasing-questions.json) · [逐题轨迹](p45-evidence/live/cells.jsonl) · [实跑汇总](p45-evidence/live/summary.json)

问法对照来自已有证据族，独立留出和人工评审仍为零。无编号和多运行问题不进入本轮新增的单 Trace 缺证路径。

```powershell
python -m unittest agent.tests.test_trace_requests
python -m agent.release_preflight --root tmp/release-data --output tmp/p45-preflight
python -m agent.evaluate_answers --root tmp/release-data --db tmp/release-data/evidence.sqlite --corpus tmp/release-data/corpus.sqlite --questions agent/eval/trace-phrasing-questions.json --labels agent/eval/trace-phrasing-labels.json --output tmp/p45-eval --arms agent_trace_documents
```
