# 完整公开开发集复测

用同一 Qwen3 32B、任务预算和已登记证据跑完两版 Agent 的 153 道公开开发题。旧版有四题未通过。候选版新增通过一题官方文档题和三题 Trace 时长题，其余逐题判定一致。从冻结的逐题文件重算评分，并向登记证据目录重放全部 630 条工具回执，输出、请求参数和数据来源均一致。

| 确定性门槛 | 旧版 | 候选版 |
| --- | ---: | ---: |
| 完整应答 | 81/85 | 85/85 |
| 部分应答 | 22/22 | 22/22 |
| 证据不足 | 46/46 | 46/46 |
| 合计 | 149/153 | 153/153 |
| 模型调用 / 工具调用 | 79 / 315 | 77 / 315 |

旧版在 `ProfilerActivity` 题上选对了声明，但初次查询与扩检均未返回对应的登记段落。候选版用该事实的检索词重新查找，然后核验并修正原声明的引用，模型调用由四次降至两次。指定引用、精确查询词或多个文档版本时，仍遵守原题限制。工具回执与原模型声明可离线重放，篡改检索词、调用来源或题面限制会被拒绝。

三道 Trace 题分别要求 Kernel 累加时长、观测窗口内无 Kernel 活动的时长，以及首尾窗口的未覆盖时长。候选版补齐了这些字段，保留原先的事件数或区间并集，并继续按 Trace 级口径解释。把漏字段的旧回答放回候选轨迹，三道题均会被离线核验拒绝。Windows 与 WSL 的故障和措辞复测一致，HTTP/SSE 结果与便携回执通过重放。

完整对照使用已发布的公开开发题。两版原始轨迹和各自的实现指纹均保留，基线用其提交复算。本轮新增 GPU 性能样本及独立盲评均为 0。[旧版逐题回执](p139-evidence/before/receipts.zip) · [候选逐题回执](p139-evidence/candidate/receipts.zip) · [全量复算](p139-evidence/live-audit.json) · [故障和措辞复测](p139-evidence/probe-wsl.json)

```powershell
python agent/p139-evidence/audit_live.py audit --stage before --checkout <基线提交的工作树> --root tmp/release-data --prepared tmp/release-preflight --output tmp/full-before.json
python agent/p139-evidence/audit_live.py audit --stage candidate --root tmp/release-data --prepared tmp/release-preflight --output tmp/full-candidate.json
python agent/p139-evidence/audit_live.py compare --before tmp/full-before.json --candidate tmp/full-candidate.json --output tmp/full-development.json
```

第一个命令使用提交 `987e131befbf7fae74df1980b1ab975be8060006`。生成候选结果所用的模型标识、采样参数、预算和题集指纹见归档的 `run.json`。
