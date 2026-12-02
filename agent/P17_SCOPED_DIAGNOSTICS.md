# 按登记范围核验数值与协议

P16 的四类失败来自精度键误选、有效数值回执之后的无依据字段，以及两个协议题的源码检索缺失或预算耗尽。本轮在能确定批次、形状和请求类型时，先从登记库找可比较的 eager 与 Graph 运行，再取得核验所需的回执。未指定精度时按形状查询所有登记键。发现多个精度、预热条件或没有完整配对时，明确返回证据不足。

数值题从两组 CSV 复算 P50、相对差异和分母。协议题用两组元数据与匹配源码核验额外 Graph 预热、正式预热、捕获、输出检查和文件写入的先后顺序。模型只能从已经通过核验的陈述中选取与问题相关的依据。涉及多个指标、额外来源或不明确的实验条件时，按通用检索流程处理。此路径已接入 HTTP 模型任务与任务恢复。[范围解析](scoped_evidence.py) · [回执核验](claim_verification.py) · [失败样本](p17-evidence/pilot/)

首轮复测发现将批次名 P00 误识别成百分位的实现问题。修正后保留首轮逐题结果。两个对照使用相同的工具接口、模型、证据和预算。选题、标准答案与 P16 的 14 道公开开发题相同。

## 开发集复测

| 指标 | 关闭登记范围解析 | 开启登记范围解析 |
| --- | ---: | ---: |
| 整题确定性门槛 | 10/14 | 14/14 |
| 数值、单位、分母各项 | 9/15 | 15/15 |
| 预期拒答 | 5/5 | 5/5 |
| 工具调用 / 模型调用 | 26 / 29 | 28 / 17 |
| 输入 token | 58,892 | 37,543 |
| 单轮端到端 P50 / P95（秒） | 5.81 / 17.13 | 2.48 / 5.52 |

新增大编码器题与 P00 编码器题均从唯一条件取了两组 CSV，模型在一次选择中提交核验结果。两个协议题分别用 5 次和 4 次工具调用取得已登记元数据与源码。缺少 Graph 组的题从一次登记查询确认没有完整配对。跨协议题仍走通用工具路径。两种策略均提交了无效形状参数，并在重复请求后拒答，均未取得 P16 曾观察到的 `config_conflict` 回执。当前拒答门槛只检查答案状态和引用是否为空，跨协议拒答的证据链仍有改进空间。[最终逐题记录](p17-evidence/final/cells.jsonl) · [最终统计](p17-evidence/final/summary.json)

首轮关闭、开启策略分别通过 8/14 与 12/14。开启策略的两个 P00 数值题都有前述路由错误。最终两种策略各跑一轮，四道题的改善与重复运行的差异均保留。该结果衡量已知开发题与规格化的工具决策，独立语义评审的样本数为 0。

## 本机模型服务连续负载

在 RTX 3090 的 Windows 回环服务上，将两个数值题、一个协议题和一个文档题交给三个会话，每题重复六次。24 个任务均取得可核验结果。23 次重叠启动尝试收到 HTTP 503 `worker_busy`，对应任务仍保持 queued，随后重试均完成。24 次跨会话查询均返回 404，24 次运行中健康探测均返回 200。按 SSE 事件序号核对每个任务的进度和终态。[负载统计](p17-evidence/service/summary.json) · [逐任务回放](p17-evidence/service/cells.jsonl)

整轮耗时 116.44 秒，约每分钟 12.37 个任务。客户端从本次启动尝试到读取终态的 P50 为 4.44 秒，P95 为 6.71 秒，P95 取最近秩。该结果来自同一设备、单模型槽、四道已知题的短时连续负载。正式容量验收仍需更长时段、不同任务分布和多设备数据。Windows 与 WSL 各通过 97 项项目回归。

## 复现

先按[交付入口](../deliveries/profiler-agent/REPRODUCE.md)重建证据，并按[合并说明](EVAL_SPLIT.md)准备原开发集。以下命令从仓库根运行。

```powershell
& $py -m agent.evaluate_answers --root tmp/release-data --db tmp/release-data/evidence.sqlite --corpus tmp/release-data/corpus.sqlite --questions tmp/unified-development/questions.json --labels tmp/unified-development/labels.json --output tmp/scoped-pairs --arms agent_release agent_scoped
```

服务负载检查使用本地回环接口和独立任务数据库。在另一个终端启动真实服务后运行下列命令，使用新的输出目录。

```powershell
& $py -m agent.check_model_service --port 8765 --rounds 6 --case legacy-large-encoder-delta --case p00-encoder-delta --case p00-sequence --case docs-graph-host --questions tmp/unified-development/questions.json --labels tmp/unified-development/labels.json --output tmp/model-service-load
```
