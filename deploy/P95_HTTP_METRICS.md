# HTTP 指标与 SSE 响应耗时

服务可通过回环 `/metrics` 提供 Prometheus 文本指标。按路由模板统计响应状态和拒绝原因，记录在途请求数，并分别统计发出响应头前的耗时和完成请求的总时长。直方图以秒为单位。现有 JSONL 运维汇总也分别列出两种耗时，单位为毫秒。[启用方式](README.md) · [Prometheus 文本格式](https://prometheus.io/docs/instrumenting/exposition_formats/)

在受控场景中，每个会话最多占用一条 SSE 流。一条流保持打开约 1.5 秒，同时尝试打开第二条流。各平台的路由 P95 均来自两条请求，一条返回 200，一条返回 429。第二条的拒绝原因是 `session_stream_full`。第一条结束时，在途请求数由 1 回到 0。

| 平台 | 响应头前 P95（ms） | 请求总时长 P95（ms） |
| --- | ---: | ---: |
| Windows | 5.644 | 1,524.826 |
| WSL | 2.015 | 1,503.077 |

用 Prometheus 官方 Python 客户端 0.23.1 解析了两份抓取结果。每份识别到 5 个指标族，两种 SSE 直方图的累计桶和总样本数一致。抓取不计入业务请求，统计标签只使用路由模板、方法、状态和受控错误码。[Windows 回执](../agent/p95-evidence/windows.json) · [WSL 回执](../agent/p95-evidence/wsl.json) · [官方解析器](https://prometheus.github.io/client_python/parser/)

在仓库根目录使用已准备的证据目录运行演练。命令启动本地服务，生成一份汇总和一份抓取样例。

```powershell
python -m agent.http_metrics_probe --root tmp/release-data --output tmp/http-metrics.json --exposition tmp/http-metrics.prom
```
