# 混合计时请求的部分回答

用户同时请求已有计时和未登记的指标时，Agent 现在会保留可核验的部分。RTX 3090 的 P00 对照可以回答 GPU Event P50，并在同一回执上说明 P99 缺失。查询同步墙钟 P95 与端到端请求 P95 时，仅返回登记的同步墙钟 P95，另列请求延迟缺口。同一问题还可以询问背景活动或预热的归因，Agent 会保留相应证据缺口。没有一项符合请求时，服务返回证据不足。

旧版与候选版使用相同的固定 Qwen3 32B 配置和证据索引，在 Windows 发出同样的 HTTP 请求并检查 SSE 终态。四道新增题覆盖三个时钟口径、中文同句归因，以及旧协议的两种已登记时钟。旧版四题均拒答，候选版全部给出部分回答。原有八道对照两版均通过。[原始 HTTP/SSE 与评分回执](p67-evidence/windows-receipts.zip)

| 执行 | 通过数 | 模型调用 |
| --- | ---: | ---: |
| 旧版，固定模型 | 8/12 | 15 |
| 候选版，固定模型 | 12/12 | 2 |
| 候选版，断开模型 | 10/10 | 0 |

断开模型的十道题与接通时的答案一致。仅需要模型的普通计时与三源诊断不在断开组。公开开发包现有 120 道题。四道新增题的 15 个数值标签从原始 CSV 复算，Agent 和固定流程使用相同工具回执时都通过四题。两种流程均保留时钟、分位数及相对变化的 eager 分母。[问题](eval/mixed-comparison-questions.json) · [标签](eval/mixed-comparison-labels.json)

第二版离线审查包纳入十份比较回执，并以预检的登记工具结果核对 P00、旧协议及跨协议冲突。离线校验合计重放 61 份 HTTP/SSE 回执，拒绝缺失分位数、显示数值、登记回执指纹或预检指纹不匹配。独立留出和人工评分仍待完成。[复现入口](../deliveries/profiler-agent/REPRODUCE.md#离线核验发布工件)

```powershell
python -m agent.attribution_probe --root <prepared-evidence> --output tmp/attribution.json
```

加 `--with-model` 可包含两道真实模型对照。加 `--workdir <baseline-checkout> --with-model --observe` 可保存旧版结果。
