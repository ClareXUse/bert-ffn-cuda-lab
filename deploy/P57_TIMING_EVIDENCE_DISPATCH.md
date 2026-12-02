# 模型槽阻塞时的计时证据调度

启用独立证据槽后，系统会让范围明确且工具预算足够的计时缺证请求在模型槽繁忙时核对登记数据。准入使用与应答相同的缺证路由，保留共享队列限额。需要生成的请求继续由模型槽按 FIFO 处理。未启用独立证据槽时使用单槽调度。[部署配置](README.md#linux-compose)

每次对照提交五个 HTTP 请求。第一个模型请求由本地协议替身阻塞到 6 秒超时，两个计时缺证请求与另两个普通任务交错入队。缺证请求分别询问无登记的 GPU Event P99 和端到端请求 P95。计时请求均通过真实只读工具取证，每个执行两次工具调用和零次模型调用。使用持久事件 ID 判定是否在被阻塞的模型任务终止前完成。

| 条件 | 在模型超时之前完成的两道计时题 |
| --- | ---: |
| Windows 旧版，证据槽开启 | 0 / 2 |
| Windows 新版，证据槽关闭 / 开启 | 0 / 2 → 2 / 2 |
| WSL 新版，证据槽关闭 / 开启 | 0 / 2 → 2 / 2 |

Windows 新版两道计时请求的入队到完成时间，在关闭证据槽时分别为 7.75 秒、9.31 秒，开启时分别为 0.97 秒、1.88 秒。每种条件只有一次受控运行。这些测量针对有固定模型阻塞的队列，支持机制核验。两个普通任务在各条件下均按提交顺序执行，其他会话访问五个任务均收到 404。[逐项记录](../agent/p57-evidence/dispatch.json)

Windows 和 WSL 各通过 197 项测试。在 Windows 另跑既有的 Trace 与跨协议对照，三道旧证据任务也都在模型超时前完成。留出候选配置已绑定此版本。独立留出评测仍待完成。[跨平台核验](../agent/p57-evidence/verification.json)

```powershell
python agent/p57-evidence/probe.py --workdir . --root tmp/release-data --separate --expect-early 2 --output tmp/p57-enabled.json
python agent/p57-evidence/probe.py --workdir . --root tmp/release-data --expect-early 0 --output tmp/p57-disabled.json
```
