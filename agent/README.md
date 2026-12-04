# Profiler Agent 数据工具

需要通过 HTTP、SSE 或 MCP 使用这些工具时，见[本地服务与复现](P09_SERVICE.md)。服务追踪和离线回放见[观测说明](P10_OBSERVABILITY.md)，真实模型开发集和评分口径见[评测报告](P11_EVALUATION.md)。 持续负载和证据库重建核验见[服务可靠性报告](P19_SERVICE_RELIABILITY.md)。默认任务队列、兼容接口与真实负载见[调度复测](P20_DURABLE_DISPATCH.md)。 多源题与指定比较的评测见[证据矩阵](P21_EVIDENCE_MATRIX.md)。 Trace 与官方文档的联合核验见[配对评测](P22_TRACE_DOCUMENT_EVIDENCE.md)。 三臂对照及独立评审操作见[评测完整性报告](P23_EVALUATION_INTEGRITY.md)。 固定流程加入源码和 Trace 后的对照见[登记证据基线](P24_REGISTERED_WORKFLOW.md)。

从仓库根目录按 [执行环境](ENVIRONMENT.md) 建立独立环境，然后运行：

```bash
mkdir -p tmp
.venv/bin/python -m agent --db tmp/evidence.sqlite index
.venv/bin/python -m agent --db tmp/evidence.sqlite list_runs
.venv/bin/python -m agent --db tmp/evidence.sqlite get_run_config '{"run_id":"3090-round02-20261201-01/002-encoder-b1-s128-fp16-graph-w100-p2"}'
.venv/bin/python -m agent --db tmp/evidence.sqlite summarize_trace '{"run_id":"3090-round02-20261201-01/054-encoder-b1-s128-fp16-profile-w100-p0"}'
.venv/bin/python -m agent --db tmp/evidence.sqlite compare_runs '{"baseline_id":"3090-round02-20261201-01/010-encoder-b1-s128-fp16-eager-w100-p2","treatment_id":"3090-round02-20261201-01/002-encoder-b1-s128-fp16-graph-w100-p2"}'
.venv/bin/python -m agent --db tmp/evidence.sqlite get_evidence '{"evidence_id":"3090-round02-20261201-01/002-encoder-b1-s128-fp16-graph-w100-p2/raw.csv"}'
.venv/bin/python -m unittest discover -s agent/tests -v
```

比较工具使用两个 ID 各自定位同配置、模式和预热次数的全部独立进程，逐进程从原 CSV 复算。返回进程 P50 中位数和范围、每进程 P95/P50、相对变化及其分母、固定提交链接和协议限制。已发布的 trace 只在索引中暴露摘要及原 trace 哈希。调用接口接受注册 ID，目录根和数据库由运维配置。

执行端已从原 CSV 复算二轮 55 个任务、45 个计时进程、9000 条采样，核对保存的统计与原数据。将 P00 正式批发布目录放到证据根后，可在 `index` 增加以下参数。目录与两批报告的相对路径保持一致。

```bash
--publication '{"root":"reports/protocol-retest-20261202","commit":"cc6703e5b621d5d30a3e3b7b9178a198086d5f7e","cohort":"3090-p00-20261202-02","prefix":"3090-p00-20261202-02"}'
```

联合导入在执行端复算得到 67 个任务、57 个计时进程和 11400 条采样。旧协议 FP16 编码器 replay 相对 eager 的 P50 中位数约低 54.91%，工具同时返回额外 Graph 预热和采样间检查、写入的限制。P00 对照约低 51.84%，返回模式准备仍不同的限制；两种协议的数据分别比较。

## 官方文档与项目语料

```bash
.venv/bin/python -m agent.corpus --db tmp/corpus.sqlite --cache tmp/docs --manifest tmp/corpus.json
```

抓取只访问配置中的 PyTorch 2.7 官方文档。网络受限时可在能访问官方站点的本机环境完成抓取，之后传入 `--offline` 从同一缓存重新构建。各缓存文件名是配置 URL 的 SHA256 加 `.html`。已观察的内容哈希、抓取时间、章节数和许可来源见 [语料清单](corpus-observed.json)，官方正文与二进制索引留本地。语料依来源分为官方文档、实验报告和导师复核案例。第一次导入新增 6 份，重跑 6 份均未重复。每个文档版本与章节块有稳定 ID。文档变更或下线后旧块仍可按 ID 展开，当前检索只用活跃版本。

## 源码检索

```bash
.venv/bin/python -m agent --db tmp/evidence.sqlite index_code
.venv/bin/python -m agent --db tmp/evidence.sqlite search_code '{"run_id":"3090-round02-20261201-01/002-encoder-b1-s128-fp16-graph-w100-p2","file":"scripts/round2_probe.py","query":"graph replay warmup capture"}'
```

索引从运行 metadata 读取实际源码提交，再从 Git 对象读取白名单内的文件。联合索引二轮与 P00 得到两个提交和 66 个语法块。若 Git 对象尚未抓取到本地，可先 fetch 对应 P00 分支。执行端联合查询用三个定位点复核了导师案例：

- 二轮 Graph 的额外 replay 预热位于旧探针的 `run`，与公共预热在同一片段里。[旧预热源码](https://github.com/ClareXUse/bert-ffn-cuda-lab/blob/abb33ed6bb5ffa594f0d9e2acd597cbbaef4818e/scripts/round2_probe.py#L117-L148)
- 二轮采样间有 CSV 写入和 GPU 数值检查，工具将两部分标记为旧协议限制。[旧采样源码](https://github.com/ClareXUse/bert-ffn-cuda-lab/blob/abb33ed6bb5ffa594f0d9e2acd597cbbaef4818e/scripts/round2_probe.py#L143-L174)
- P00 对应新版 `measure` 函数，实际阶段次数由同一运行的 metadata 提供。[修正后源码](https://github.com/ClareXUse/bert-ffn-cuda-lab/blob/8aa38030e068600895bc1a8169f1ed8adbe0f7fb/scripts/timing_protocol.py#L27-L46)

## 混合检索

`python -m agent.retrieval` 提供 `search_docs` 的本地入口，支持 BM25、向量、RRF 和可选重排。开发集结果、模型清单、运行方式和限制见 [检索对照报告](RETRIEVAL_EVALUATION.md)。
