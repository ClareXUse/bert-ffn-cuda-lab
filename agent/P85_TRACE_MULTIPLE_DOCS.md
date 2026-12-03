# Trace 与多条官方文档的联合核验

在 RTX 3090 用同一版 Qwen3 32B 重跑了 38 道公开开发题。六道新题要求将登记 Trace 与两到三条 PyTorch Profiler 文档一起核对，Agent 的整题通过数从 1/6 提升到 6/6。另有 32 道原有的多源题，通过数从 28/32 提升到 32/32。[逐题复算结果](p85-evidence/replay-summary.json)

| 同一题目、模型和预算 | 原 Agent | 候选 Agent | 候选固定流程 |
| --- | ---: | ---: | ---: |
| 新增两个或三个文档事实，含两道缺证题 | 1/6 | 6/6 | 6/6 |
| 原有多源开发题回归 | 28/32 | 32/32 | 未运行 |

原 Agent 在四道文档齐备的新题上均未答全，也未能为缺失的 PyTorch 2.5 文档保存指定工具回执。候选版按问题中的版本逐项检索，把文档陈述和对应摘录验证后交给模型。四道可回答题各进行一次真实模型调用。缺文档版本和缺 Trace 两道题保存了所请求范围的失败回执。故障注入还验证了摘录错误和模型只选部分候选时的处理。[新增题目](p85-evidence/questions.json) · [标签](p85-evidence/labels.json) · [修改后回执](p85-evidence/multi-after/)

原有四道失败题的来源和文档陈述都通过了检查。漏掉的字段是 kernel 执行区间并集，以及首尾 kernel 时间窗中未被覆盖的时间。补上两种明确的指标措辞后，四题均返回了全部指定字段和单位。[原题与标签](p85-evidence/registered-questions.json) · [修改前回执](p85-evidence/registered-before/) · [修改后回执](p85-evidence/registered-after/)

Windows 服务上还通过实际 HTTP 任务提交了三条请求，并从首个 SSE 事件断开后续读到终态。三文档题通过，两个缺证任务保存了指定的失败回执。历史评测重放仍按封存时的字段解析还原原答复，当前候选答复采用修正后的字段解析。[HTTP 核验](p85-evidence/http-verification.json)

本轮使用同一份历史证据库、同一模型摘要和相同预算。新题已并入 126 道公开开发题，独立题和人工评审计数仍为 0。40 道独立题与两位盲评审查仍是发布验收条件。[固定配置](p85-evidence/evaluation-config.json) · [当前独立命题包](p85-evidence/holdout-authoring.zip)

## 复算

在仓库根目录使用已安装项目依赖的 Python 运行 `python agent/p85-evidence/replay.py --output trace-document-comparison.json`，可离线核验四次运行的 82 份回执、公开标签和逐题得分，并根据回执重建数值与文档陈述。[文件清单](p85-evidence/artifact-manifest.json)
