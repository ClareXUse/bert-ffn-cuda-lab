# 发布候选的代码、案例记忆和检索消融

在 RTX 3090 设备上用固定的 Qwen3 32B 对当前发布候选做了五组对照。原配置通过六道公开开发题。关闭代码检索后，两道协议题和一道需要文档、代码及实验数据的联合题均未通过。三道题都明确要求核对源码，其中联合题在关闭代码时未通过结论核验。保留代码工具有这三道题的直接证据。

| 配置 | 确定性门槛 | P50 / P95（秒） | 工具调用 | 输入 / 输出 token |
| --- | ---: | ---: | ---: | ---: |
| 当前候选，BM25 | 6/6 | 3.04 / 5.19 | 17 | 26,384 / 218 |
| 关闭代码工具 | 3/6 | 3.76 / 61.80 | 9 | 40,429 / 2,086 |
| 加入已审阅案例提示 | 6/6 | 4.03 / 5.77 | 17 | 26,622 / 217 |
| 文档检索改用 RRF | 6/6 | 7.98 / 14.18 | 17 | 26,327 / 236 |
| RRF 加文档重排 | 6/6 | 6.56 / 15.89 | 17 | 26,376 / 218 |

案例提示实际用于三个批次明确的题目，未增加通过题数。三个有文档检索标注的题目在 BM25、RRF 和 RRF 加重排下均命中前五。MRR 依次为 0.833、1.000 和 0.833。请求缺失的 PyTorch 2.6 版本时，五组均保留受约束的缺证终态。当前证据支持保留 BM25 为默认路径，案例提示和重排用于可选对照。

题集在运行前从已发布的 120 道开发题中选定，包含两道官方文档题、两道源码与协议题、一道三源联合题和一道缺失版本题。模型版本、采样、预算、语料及答案核验保持一致。每题轮转五个配置的执行顺序。P95 用最近秩，在六个观测中对应最大值。两组混合检索包含 WSL 子进程启动、CPU 模型加载和检索，耗时是整条诊断的墙钟时间。Windows 首轮试跑使用的 Python 3.10 缺少 `hashlib.file_digest`，保留这轮的错误与封存指纹，随后在固定的 WSL 环境重跑五组。以上数据来自重跑。题量和选题范围只支持开发集内的判断，独立评测仍待完成。[逐题复算](p79-evidence/windows-replay.json) · [检索环境和首轮失败](p79-evidence/retrieval-environment.json) · [封存轨迹](p79-evidence/study/receipts.zip)

## 复现

在仓库根目录执行以下命令，离线校验原始逐题文件、发布题目与标注、引用、分数和汇总。

```powershell
& $py agent/p79-evidence/replay.py --output tmp/release-ablation-replay.json
```

重新跑模型时，使用当前发布预检的证据目录及固定 Qwen3 模型，按检索模型清单准备模型目录。用 Python 3.12.16 和记录的 CPU 依赖运行 `agent.retrieval --build`，向量文件与证据目录中的 `corpus.sqlite` 配套。`$launcher` 指向审查端的 JSON 参数数组，内容是可启动 `python -m agent.hybrid_documents --corpus <corpus.sqlite> --vectors <vectors.sqlite> --models <模型目录>` 的逐项参数，执行端的路径都指向同一批文件。在 Windows 上用 PowerShell 执行。

```powershell
& $py -m agent.evaluate_answers --root $evidence --db "$evidence/evidence.sqlite" --corpus "$evidence/corpus.sqlite" `
  --questions agent/p79-evidence/study/questions.json --labels agent/p79-evidence/study/labels.json `
  --output tmp/release-ablation-new --retrieval-command $launcher --vector-db $vectors --retrieval-models $models `
  --arms agent_trace_documents agent_trace_documents_no_code agent_trace_documents_case_memory `
    agent_trace_documents_rrf agent_trace_documents_rrf_rerank
```
