# 并发事件流的会话配额

服务进程最多打开 16 条任务 SSE 流。部署可通过 `PROFILER_SESSION_STREAM_LIMIT` 或 `--session-stream-limit` 给每个会话设置配额，命令行参数优先。默认 0 表示只使用进程容量。服务验证任务归属后再检查配额，先判断会话配额，再判断进程容量。客户端断开或事件流结束后释放位置。

| Windows 回环对照 | 首个会话接入数（请求 16） | 后续三个会话接入数（共请求 12） | 满载时第五会话的 8 个请求 |
| --- | ---: | ---: | --- |
| 原版 | 16 | 0 | `503 worker_busy` |
| 候选版，默认全局限额 | 16 | 0 | `503 stream_full` |
| 候选版，每会话限 4 | 4 | 12 | `503 stream_full` |

开启会话配额后，首个会话的其余 12 个请求收到 `429 session_stream_full`。候选版的 429 和 503 都带一秒的 `Retry-After`，两个错误码分别出现在请求遥测中。满载时，`/health` 和证据 `/ready` 返回 200，跨会话请求返回 404。真实历史计时查询的返回内容与满载前一致。释放一个连接后，第五个会话成功接入，取消任务后用 `Last-Event-ID` 精确续读两条终态事件。

检查使用临时回环服务和登记的实验记录，任务仅注册、订阅和取消。结果适用于这个单进程配置，部署容量仍需按实际负载评测。[Windows 对照回执](../agent/p72-evidence/windows-sse-admission.json)

```powershell
python -m agent.sse_admission_probe --root <prepared-evidence> --output tmp/sse-admission.json
```

加 `--mode global-only` 验证仅设进程配额。提供原版检出时，用 `--mode baseline --workdir <baseline-checkout>` 重跑基线。
