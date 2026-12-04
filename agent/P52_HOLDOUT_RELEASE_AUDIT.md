# 三种评测策略的发布重放

发布工具以冻结承诺、候选配置和原始结果为输入。它核对三种策略是否完成同一组题，复算逐题分数、引用、计时与调用成本。对已回答的结论，它从保存的工具回执重做主张校验并重建显示文本。部分 Trace 应答核对可用字段和缺证回执。盲评评分只有在发包口径与冻结口径一致时才计入。[发布命令](../deliveries/profiler-agent/REPRODUCE.md#审查端独立评测)

计划的 40 道留出题全部完成双人独立共识后，发布检查才通过。双方都失败或只有一侧通过的题保留在成对分母中。满样本但缺评时仍生成汇总，以便审查端看到缺评和分歧。逐题记录、题面、参考答案和评分人信息留在审查端。

选三道既有开发题跑了 Qwen3 32B 本地工具链，覆盖部分 Trace、Trace 加版本化官方文档和同步墙钟 P95。九份答案均从原始记录重放通过。人为修改一份已核验应答的展示文本并重新生成全部相关哈希，程序仍拦下改动。[真实开发对照与复算](p52-evidence/public-replay.json) · [封存结果](p52-evidence/public-comparison/result-manifest.json)

| 策略 | 确定性整题通过 | 模型调用 | 工具调用 | P50 | P95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 文档 RAG | 0 / 3 | 3 | 3 | 1.80 s | 7.65 s |
| 固定登记证据流程 | 1 / 3 | 3 | 5 | 7.00 s | 16.35 s |
| Agent | 3 / 3 | 2 | 5 | 2.44 s | 2.80 s |

这些题用于验证重放，包含已知的工具路由和显示场景。每种策略只有三次请求，P95 取最近秩即当组最大值。当前无法据此推断通用准确率或生产延迟。另用 40 道合成题全程演练冻结、生成记录和发布审计。三种策略共 120 份记录全部复算，缺少评分时发布保持待完成。独立留出题和人工评分仍均为零。[合成演练](p52-evidence/pipeline-rehearsal.json) · [跨平台核验](p52-evidence/verification.json)

```powershell
python agent/p52-evidence/replay_public.py --output tmp/p52-public-replay.json
python -m unittest agent.tests.test_release_evaluation
```
