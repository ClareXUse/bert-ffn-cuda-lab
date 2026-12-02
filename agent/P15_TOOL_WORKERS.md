# 工具进程复用与实机对照

在 Windows 上拆分测量同一个文档请求。空 Python 进程、导入工具模块和一次性完整查询各测 12 次，轮换执行顺序。三者中位数分别为 42.3、276.8 和 289.6 ms。导入工具模块所在的冷启动路径解释了单次查询的大部分耗时。测量包含进程启动、执行和退出，不把三个中位数当作可相加的阶段。[独立进程测量](p15-evidence/cold-process.json)

直接 HTTP 和 MCP 工具现可通过 `--reuse-tool-workers` 复用最多四个子进程。每个子进程一次处理一项，仍执行原来的参数校验、只读查询和引用检查。遇到超时、调用被取消或格式异常时终止并回收进程，下一次请求可启动新进程。启动参数由本地服务操作端控制。每次调用都会重新读取证据索引。[实现](tool_workers.py) · [故障回归](service_tests/test_tool_workers.py)

## 实测

Windows Python 3.10.6 上部署两个回环服务，共用从固定来源重建的证据库，均开启 OpenTelemetry。一次性运行、复用、复用、一次性运行、一次性运行、复用的顺序各跑一组。每组对同一文档查询测 1、4、16 并发各五个批次。保留首次扩充进程池时的较慢样本。

| 并发 | 一次性运行 P50 / P95（ms） | 复用 P50 / P95（ms） | 一次性运行成功 | 复用成功 |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 291.27 / 328.66 | 10.36 / 11.93 | 15/15 | 15/15 |
| 4 | 328.49 / 337.20 | 13.25 / 27.56 | 60/60 | 60/60 |
| 16 | 334.63 / 353.93 | 24.39 / 42.63 | 60/240 | 130/240 |

延迟只统计成功请求，P95 使用最近秩。16 并发中剩余请求均返回 HTTP 503 `tool_busy`。两种模式在所有突发阶段保持健康，结束后返回相同引用。四个复用槽已启动时，Python worker 与 Windows 虚拟环境启动器的私有内存合计约 89.6 MiB，此值是一次抽样。七种工具的成功响应和四种错误响应逐项一致，两种模式的独立 MCP 客户端也取得与 HTTP 相同的文档结果。[配对样本与逐请求记录](p15-evidence/transport-ab.json) · [内存抽样](p15-evidence/worker-memory.json)

带复用选项的服务仍通过一次真实 Qwen3 32B 文档任务和 SSE 续读。模型任务内部仍用一次性工具进程，因此上述延迟差异仅适用于服务直接调用。Windows 和 WSL 各通过 91 项项目回归，包括超时回收、异常帧、取消后的恢复与路径约束。模型服务容量和持续时延另行验收。[服务任务记录](p15-evidence/model-task.json)

四套开发题按 ID、题面和标注检查后，合计 11 道不同题、8 个模板族。其中只有一道题要求实验、源码和官方文档三类来源。该盘点为扩大题集和独立冻结提供目前的开发基线。[题集盘点](p15-evidence/development-inventory.json)

## 复现

从[交付入口](../deliveries/profiler-agent/REPRODUCE.md)准备索引与锁定环境。两个终端使用同一个证据根和不同任务数据库，各启动服务。复用端指定 `--reuse-tool-workers`。以下命令应使用新建的任务库、追踪文件及未占用的本地端口。

```powershell
# 两条服务启动命令分别执行
& $py -m agent.service --port 18775 --store tmp/tool-one-shot.sqlite --telemetry-file tmp/tool-one-shot-spans.jsonl --root tmp/release-data --db tmp/release-data/evidence.sqlite --corpus tmp/release-data/corpus.sqlite
& $py -m agent.service --port 18776 --store tmp/tool-reuse.sqlite --telemetry-file tmp/tool-reuse-spans.jsonl --root tmp/release-data --db tmp/release-data/evidence.sqlite --corpus tmp/release-data/corpus.sqlite --reuse-tool-workers
```

用相同客户端按上述顺序调用 `python -m agent.check_service_load --port <端口> --output <新路径>`。可先用[配对记录](p15-evidence/transport-ab.json)中的参数验证七个工具，只进行文档查询预热也能比较两种模式的响应延迟。未指定复用选项时，服务沿用一次性工具进程。
