# M1 文档检索开发集对照

2026-12-02，在 RTX 3090 开发端的 WSL2 CPU 上运行。语料有 172 个段落，其中 PyTorch 2.7 官方资料 162 个。13 道开发题覆盖 API 精确查询、英文及中文自然语言、中英混合问题，每题标注一个目标章节。先用 9 道题核对标注和词法流程，随后补 4 道纯中文题，再运行完整对照。另用一条 PyTorch 2.5 查询验证版本过滤，结果为 `source_version_missing`。

| 方法 | 输入 | 命中前五 | Recall@5 | MRR@5 | CPU P50 / ms | CPU P95 / ms |
|---|---|---:|---:|---:|---:|---:|
| BM25 | 正文 | 9/13 | 69.2% | 0.654 | 15.1 | 19.2 |
| BM25 | 标题、章节及正文 | 9/13 | 69.2% | 0.692 | 14.9 | 16.2 |
| 稠密检索 | 标题、章节及正文 | 8/13 | 61.5% | 0.577 | 41.7 | 61.3 |
| RRF | 标题、章节及正文 | 9/13 | 69.2% | 0.692 | 41.6 | 42.8 |
| RRF 加交叉编码器重排 | 标题、章节及正文 | 10/13 | 76.9% | 0.692 | 395.4 | 520.8 |

章节上下文改善了 BM25 的平均倒数排名。RRF 在本集没有提高命中数或 MRR。重排增加的命中来自页锁定内存的中文提问，跨流依赖、批量与切片计算的误差，以及线性代数的非有限输入仍未命中。重排耗时明显增加，当前证据只支持保留独立开关。这里的计时在模型预热后顺序运行，每题每种方式查询一次，P95 在 13 条观测中对应最大值。没有测模型冷启动、并发负载或独立留出题。

向量使用 [multilingual-e5-small](https://huggingface.co/intfloat/multilingual-e5-small/tree/614241f622f53c4eeff9890bdc4f31cfecc418b3)，384 维，按 attention mask 平均池化，并做 L2 归一化。RRF 常数为 60，对 BM25 和向量各取前 20，重排使用 [mMARCO mMiniLMv2](https://huggingface.co/cross-encoder/mmarco-mMiniLMv2-L12-H384-v1/tree/1427fd652930e4ba29e8149678df786c240d8825) 对融合前十评分。模型许可、revision 与下载文件哈希见 [模型清单](retrieval-models.json)。SQLite 保存 float32 向量，按 scope 过滤后做精确内积排序。已提供 PostgreSQL/pgvector 部署适配，连接和执行结果仍待 P12 的实际数据库验证。

## 复算与运行

源脚本固定于 [评测提交](https://github.com/ClareXUse/bert-ffn-cuda-lab/commit/750216f)。[原始逐题结果](retrieval-results.json)记录 65 条查询、完整候选 ID 和排名、目标章节、命中位置、耗时、语料与向量缓存哈希。按 `first_relevant_rank_at_5` 复算 Recall@5 和 MRR@5，未命中的倒数排名为零。模型权重和缓存按项目约定留本地。

先按 README 构建语料。另建 Python 3.12.16 虚拟环境，在同一个虚拟环境安装 `reports/4070-local-validation/requirements-observed.txt`（实际使用其中锁定的 PyTorch 2.7.1+cu126、Transformers 4.57.6）以及 `agent/requirements.lock`。通过官方模型站获取模型清单指定 revision 与文件，分别放入模型根目录的 `embed/` 和 `rerank/`，并将清单保存为 `manifest.json`。加载会核验文件哈希，仅从本地加载 safetensors。以下命令在仓库根目录运行：

```bash
python -m agent.evaluate_retrieval --corpus tmp/corpus.sqlite --vectors tmp/vectors.sqlite \
  --models tmp/retrieval-models --source-commit "$(git rev-parse HEAD)" --out tmp/retrieval-evaluation.json
python -m agent.retrieval --corpus tmp/corpus.sqlite --vectors tmp/vectors.sqlite \
  --models tmp/retrieval-models --search '{"query":"CUDA Graph replay overhead","version":"2.7","kind":"official_docs","method":"rrf"}'
```
