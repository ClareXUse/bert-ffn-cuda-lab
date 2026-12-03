# 从原始采样离线复算 BERT 计时

第五版审查包收录两次 RTX 3090 已发布对照的 2,400 条采样。每批 eager 和 CUDA Graph 各含三个独立进程，每进程保留 200 条原始记录。两次对照使用同一个 BERT encoder 输入形状 B1/S128、FP16 和 100 次标记预热。审查者可以从 ZIP 内的 CSV 离线重建计时对照。[运行及核验入口](REPRODUCE.md#离线核验发布工件)

审核程序将两份来源清单与固定 Git 发布的摘要比较，再逐个核对原始运行计划、进程元数据、CSV 和摘要。它从原始计划找出两组全部符合条件的成功进程，重算各进程 P50/P95，并重建 `compare_runs` 回执。新回执应与预检中的登记摘要一致，P00 回执还逐项与证据页使用的回执比较。[P00 计时发布](https://github.com/ClareXUse/bert-ffn-cuda-lab/tree/cc6703e5b621d5d30a3e3b7b9178a198086d5f7e/reports/protocol-retest-20261202) · [旧批计时发布](https://github.com/ClareXUse/bert-ffn-cuda-lab/tree/3d949c5a4afcff12a49509d8ad3c3444a198335e/reports/round02/3090-validation)

| 批次与时钟 | eager P50 / P95（ms） | Graph P50 / P95（ms） | P50 相对变化 |
| --- | ---: | ---: | ---: |
| P00 CUDA Event | 2.720 / 3.979 | 1.310 / 2.166 | −51.84% |
| P00 同步墙钟 | 3.050 / 4.253 | 1.372 / 2.381 | −55.03% |
| 旧批 CUDA Event | 2.573 / 4.488 | 1.160 / 2.038 | −54.91% |
| 旧批同步墙钟 | 2.925 / 4.801 | 1.241 / 2.246 | −57.57% |

表中每格的 P50/P95 都先在各进程内计算，再取三进程中位数。相对变化使用同一批、同一时钟下 eager 的 P50 中位数作为分母。旧批 Graph 额外执行了 replay 预热，采样循环中夹有检查和 CSV 写入，旧批差异用于探索。P00 将这些阶段分开，报告的是两种执行模式在指定条件下的观测差异。[原口径与修正协议](PROJECT_EVIDENCE.md)

断网演练检查了等长 CSV 改动、同时改写 CSV 和包内发布清单、移除一个进程 CSV，以及伪造一致的 P95 回执与预检摘要。四种输入均被拒绝。本轮使用历史发布数据。包内仍列出 126 道公开开发题，独立留出题和人工盲评分开验收。[40 个输入与 Git 发布对象](p90-evidence/published-inputs.json) · [复核程序](p90-evidence/rehearse.py) · [文件及哈希](p90-evidence/artifact-manifest.json)
