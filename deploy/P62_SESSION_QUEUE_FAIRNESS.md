# 共享模型队列的会话轮转

在相同的三会话突发请求下，按会话轮转将两个小会话的首个派发位置从第 9、10 位提前到第 3、4 位。每种策略均完成全部 12 项请求。同一请求在两种策略下给出相同的答案和引用。[Windows 原始回执](p62-evidence/windows-receipts.zip)

| 策略 | A 首项 | B 首项 | C 首项 | 完成数 |
| --- | ---: | ---: | ---: | ---: |
| 全局 FIFO | 1 | 9 | 10 | 12/12 |
| 会话轮转 | 1 | 3 | 4 | 12/12 |

A 持有首个模型槽，再提交 7 项。B、C 各提交 2 项，均在首项释放前入队。两个条件使用相同入队顺序、证据索引、会话上限 8 和同样的 HTTP 模型替身。替身在其余任务完成入队前阻塞首项。任务通过实际 HTTP 服务运行，从 SSE 的 `started` 和 `finished` 事件核对派发顺序与串行执行。每份答案的登记 Trace 均显示 639 个 kernel 事件。两个条件都验证了跨会话读取返回 404。

轮转按会话上次模型派发的事件顺序计算优先级，初次派发的会话使用队首的入队事件。同一会话与同一策略内仍按入队顺序处理。会话轮次与模型任务的开始事件在同一个 SQLite 事务保存。回归覆盖旧库打开、轮次在重新打开数据库后保留，以及证据任务不占模型轮次。

另做一次 Windows 服务重启演练。进程退出后，在原库写入 A1、A2、B1、C1 和一条晚于这些入队事件的 A 会话派发记录。新服务读取同一库，按 B1、C1、A1、A2 派发并全部完成。[重启结果](p62-evidence/windows-restart.json)

默认策略为 FIFO。启用轮转使用 `--queue-policy session-round-robin`，Compose 对应 `PROFILER_QUEUE_POLICY=session-round-robin`。本次证据支持一个模型槽、三个已登记会话、指定突发顺序下的派发结论。实际推理延迟、吞吐和多设备容量需要另测。[部署说明](README.md)

```powershell
python -m agent.session_fairness_probe --root <prepared-evidence> --output tmp/session-dispatch.json
```

证据根目录可由发布预览生成。Linux CI 运行同一个对照，保存 `session-dispatch.json`。记录包含逐项原始回执和事件，校验清单给出 Windows 工件指纹。候选版按更新后的持久化代码重新计算评测运行指纹，沿用原有题目、模型配置和工具回执校验。[审查预览](../deliveries/profiler-agent/REPRODUCE.md#一次运行审查预览) · [清单](p62-evidence/artifact-manifest.json)
