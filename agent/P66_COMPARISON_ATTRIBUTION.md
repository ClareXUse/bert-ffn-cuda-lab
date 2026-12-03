# 计时数值与未解决的归因

比较请求可以同时返回已核验的计时数值和结构化的归因缺证说明。四道混合开发题覆盖背景 GPU 活动、主机提交、预热历史，以及两项归因并列。旧版通过零道，新版全部通过，断开模型端点后得到相同的四份答案。测量沿用登记的原始 CSV、分位口径和 eager 分母。[逐题回执](p66-evidence/windows-receipts.zip)

Windows 上两版均使用固定 Qwen3 32B 和同一证据索引，经真实 HTTP/SSE 执行八道题。四道对照在两版均通过，包含普通计时、三源诊断、运行配置冲突及未登记 P99。全组从 4/8 增至 8/8，模型调用从 13 次降到 2 次。新版剩余两次用于普通计时和三源诊断。断开模型端点后，四道混合题及两道拒答对照均通过。

以主机提交题为例，回答保留 RTX 3090 P00 的 GPU Event P50 与同步墙钟 P95 及各自分母，并指出这组对照缺少将主机提交与准备、设备执行分别隔离的测量。旧协议中的额外 replay 预热仍按协议记录解释。候选版只从计时回执认定观测量，归因说明标明下一层证据缺口。

HTTP/SSE 用 `partial_answer` 记录这种结果。离线回放从同一份 `compare_runs` 回执恢复计时声明、引用、两条运行 ID 和归因主题。改动数值、归因主题、显示文本或回执位置都会导致回放失败。可比较性冲突及仅请求未登记 P99 的情况保持证据不足。显式要求源码和官方文档的三源诊断沿用原有取证流程。

四道混合题加入公开开发包。其 15 个计时标签由原 CSV 独立复算。固定工作流和 Agent 在相同回执上均通过四道，两个流程都无需模型生成。正式独立留出与人工评分仍待验收。[公开题](eval/comparison-attribution-questions.json) · [证据清单](p66-evidence/artifact-manifest.json)

```powershell
python -m agent.attribution_probe --root <prepared-evidence> --output tmp/attribution.json
```

可加 `--with-model` 同时检查普通计时和三源诊断。比较旧检出时加 `--workdir <baseline-checkout> --with-model --observe` 保留原始失败。Linux 发布 CI 在隔离实际模型时验证六道题。
