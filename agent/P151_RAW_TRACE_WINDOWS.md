# 用原始 Trace 区分采集窗口与主机标记

RTX 3090 的独立 FFN Trace 有 15 个 kernel。对应的主机提交都位于各自的 `bert_ffn` 标记内，15 个 kernel 却都在对应标记结束后才启动。它们都在 Trace 的采集边界内结束。对同一批 kernel 按对应主机标记做时间重叠判断，会得到 0 个。新版离线审计同时报告时间关系和提交关联，可用来核对这类异步执行。[发布清单](../reports/home-3090-wsl-20261201/profile/trace-manifest.json) · [Kineto 导出源码](https://github.com/pytorch/kineto/blob/main/libkineto/src/output_json.cpp)

| RTX 3090 Trace 与主机标记 | 记录的 kernel | 关联到标记内提交 | 与对应主机标记重叠 | 在对应主机标记结束后启动 |
| --- | ---: | ---: | ---: | ---: |
| WSL 独立 FFN，`bert_ffn` | 15 | 15 | 0 | 15 |
| WSL 编码器，`bert_encoder` | 639 | 639 | 585 | 54 |
| Windows 失败采集，`bert_ffn` | 0 | 0 | 0 | 0 |

编码器 Trace 内的 12 层 FFN 另作复算。每层 3 次调用、15 个已关联 kernel，合计 180 个均在各自的主机标记结束后启动，与原逐层归属统计一致。Windows 文件记录了 78 个 CPU 算子，CUDA 提交和 kernel 均未记录。该份采集状态沿用发布清单的失败记录。[原逐层分析](../reports/home-3090-wsl-20261201/REPORT.md) · [Windows 失败清单](../reports/home-3090-windows-20261201/profile-native-failed/trace-manifest.json)

入口使用 Chrome JSON 中的 `Trace` 完整事件确定已记录的采集窗口，以 `correlation` 和 `External id` 关联明确的主机启动与 kernel。标记归属按启动时间和主机进程、线程匹配。缺失或重复的关联、时序冲突以及同线程的重叠标记有独立记录。输入支持 JSON 和 gzip，可核对解压后文件的 SHA-256。Windows 与 WSL 对三份原始文件的审计逐字节一致。CI 用合成场景验证算法，并依据发布清单核对随包的精简结果。所有测量来自已有 Trace。[复算记录](p151-evidence/audit.json)

```powershell
python -m agent.trace_window_audit --trace <原始Trace文件> --range bert_ffn --expected-sha256 <清单中的摘要> --output tmp/trace-window-audit.json
python agent/p151-evidence/probe.py --raw-root <保存三个历史运行的results目录> --output tmp/registered-trace-window.json
```
