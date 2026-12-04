# Trace 请求字段覆盖检查

加入请求字段核验后，Agent 在 24 道新公开开发题上从 19/24 提高到 24/24。固定取证后选择已核验声明的方式从 20/24 提高到 24/24。旧版会在只取得 Kernel 摘要时，把要求 SM 占用率、端到端 P95 延迟或精确进程归因的问题标为已回答。

新版本识别单条明确登记运行的中英文测量请求。控制器检查正确运行的成功 Trace 回执，发现必答字段缺失时保存拒答，附运行 ID、缺失字段、已登记的指标和原始 Trace 哈希。摘要中有 Kernel 计数或文档说明时，仍须核对用户要求的其它测量。显式排除的指标以及询问摘要能否支持某类推断的问法纳入可回答对照。

| Agent 指标 | 原版 | 加入覆盖检查 |
| --- | ---: | ---: |
| 完整答复或拒答 | 19/24 | 24/24 |
| 应拒答 | 7/12 | 12/12 |
| 应答题 | 12/12 | 12/12 |
| 模型生成次数 | 24 | 12 |

两个方案各有 12/12 条拒答回执通过复算。两种方案分别有 24/24 和 24/24 道题在修改前后取得相同的成功 Trace 回执。旧版 60 道公开题以 Agent 复跑，60/60。三批共封存 156 个逐题单元。[逐题变化和回执核验](p26-evidence/comparison.json)

本机真实 HTTP 服务另验证两个缺失字段请求。一个只传 question，另一个同时指定 PyTorch 官方文档。两者均返回可追查的拒答并通过跨会话读取检查，SSE 保存成功取证和结束事件。[服务回执](p26-evidence/service-smoke.json)

本轮使用 RTX 3090 上的固定 Qwen3 32B，复用已登记的数据。检测覆盖 SM 占用率、端到端延迟、GPU 利用率、GPU 功耗、显存带宽、进程归因、峰值显存和主机侧启动开销的明确问法。跨运行和开放语义需求仍待更广的验证。84 道公开题已合并用于后续泄漏检查。独立留出、人审与多设备验收仍待完成。

## 复现

Windows 和 WSL 各通过 123 项回归，两侧的逐题审计文件逐字节一致。[原始答复和工具回执](p26-evidence/) · [公开题集合并记录](p26-evidence/development-assembly.json) · [文件清单](p26-evidence/artifact-manifest.json)

按[部署复现入口](../deliveries/profiler-agent/REPRODUCE.md)准备证据和模型，按[题集说明](EVAL_SPLIT.md)组装原 60 题。将三个评测目录各自的 receipts.zip 解到与其 run.json、summary.json 和 result-manifest.json 同一目录。复跑原版时检出 P25 提交，复跑改进版时用本提交。两者使用同一份 P26 新题和标签，使用下列参数中的两个评测臂。

```powershell
& $py -m agent.evaluate_answers --root tmp/release-data --db tmp/release-data/evidence.sqlite --corpus tmp/release-data/corpus.sqlite --questions agent/eval/trace-coverage-questions.json --labels agent/eval/trace-coverage-labels.json --output tmp/trace-coverage-candidate --arms agent_trace_documents workflow_registered_candidates
& $py -m agent.audit_trace_coverage --baseline tmp/trace-coverage-baseline --candidate tmp/trace-coverage-candidate --regression tmp/trace-coverage-regression --questions agent/eval/trace-coverage-questions.json --labels agent/eval/trace-coverage-labels.json --missing agent/eval/trace-coverage-missing-metrics.json --old-questions tmp/unified-development/questions.json --old-labels tmp/unified-development/labels.json --output tmp/trace-coverage-audit.json
```
