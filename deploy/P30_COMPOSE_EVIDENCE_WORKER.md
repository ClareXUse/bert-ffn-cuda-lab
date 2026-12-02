# P30 Compose 满队列与独立证据槽

在 GitHub Actions 的 Linux 容器中，用同一份 RTX 3090 Trace 摘要对照默认单槽和可选独立证据槽。两种配置都接纳 16 个排队或执行中的任务，第 17 个提交返回 HTTP 503、`queue_full` 和 `Retry-After: 1`。取消任务后，请求可以重新提交。模型调用阻塞时，默认单槽的两个证据任务均保持排队；开启独立证据槽后，两个任务都在模型返回前完成，分别给出 SM 占用率和端到端 P95 延迟的缺证回执。[容器运行](https://github.com/ClareXUse/bert-ffn-cuda-lab/actions/runs/46925492282)

| 检查项 | 默认单槽 | 独立证据槽 |
| --- | ---: | ---: |
| 共享队列上限 | 16 | 16 |
| 满队列时重复提交产生的该任务入队事件 | 1 | 1 |
| 收到取消确认的填充任务 | 13/13 | 13/13 |
| 模型阻塞期间完成的证据任务 | 0/2 | 2/2 |
| 模型返回 HTTP 503 后按提交顺序完成的模型任务 | 2/2 | 2/2 |

模型首个请求在测试中由同步闸门阻塞。填满队列后先取消两个填充任务，提交两个证据任务，再取消其余填充任务。其他会话尝试取消任务均收到 404。打开闸门后，第一个模型任务保留 `model_http_error`；后两个模型任务按 FIFO 依次返回同一 Trace 中记录的 639 个 kernel 事件。两个证据任务均只调用一次 `summarize_trace`，没有模型调用。

在独立证据槽的五个观察任务全部结束后，使用 `docker compose up --force-recreate profiler` 重建服务容器。从原任务卷读取的 5 份结果和 5 份 SSE 历史与重建前逐项相等，其他会话访问五个任务均返回 404。Ollama 端点关闭时，重建后的服务也完成了一个新的缺证请求。这里验证的是任务结束后的容器重建。测试在模型端使用可控的 HTTP 协议替身，运行中的租约恢复与容器内真实模型推理留待对应验收。[容器回执](p30-evidence/evidence-dispatch-receipts.json)

## 复现与核验

`PROFILER_SEPARATE_EVIDENCE_WORKER=1` 通过 Compose 传给 `profiler`，`0` 和未设置使用默认单槽。直接运行 Python 服务时，显式的 `--separate-evidence-worker` 或 `--no-separate-evidence-worker` 优先于环境变量。Linux CI 先跑 P28 冷启动测试，再在同一隔离项目中运行 `python -m deploy.compose_evidence_dispatch_smoke --workdir tmp/compose-ci`。Compose 版本为 5.1.3。Windows 和 Linux 的离线套件各通过 133 项测试。[启动说明](README.md) · [Compose 插值文档](https://docs.docker.com/reference/compose-file/interpolation/)

下载的 CI ZIP 按 GitHub 返回的 SHA-256 校验。归档保留完整的任务结果与 SSE 事件，容器重建后的回执包含每份结果和事件历史的 SHA-256。[归档来源](p30-evidence/artifact-origin.json) · [文件清单](p30-evidence/artifact-manifest.json)
