# 通过 Prometheus 观察持久队列

启用 `--prometheus-metrics` 后，调度进程的 `/metrics` 提供一份只读任务库快照。`profiler_scheduler_queue_tasks` 按等待、持有租约、模型退避、等待恢复和已到期分组。五组的总和为持久队列深度，包含仍占队列位置的执行任务。仅登记、尚未请求派发的任务不计入队列。共享任务库有多个网关时，从调度进程端口抓取这组样本即可。[部署配置](README.md) · [Prometheus 文本格式](https://prometheus.io/docs/instrumenting/exposition_formats/)

Windows 和 WSL 用真实回环 HTTP 服务、共享 SQLite 任务库及模型协议替身完成相同演练。两个服务进程分别承担网关和调度角色。上一候选完成了同样的任务，当时抓取的是 HTTP 指标。新指标在 HTTP 请求结束后仍能显示积压，并区分模型执行槽占用和退避等待。

| 抓取时的场景 | 观察结果 |
| --- | --- |
| 一个模型任务保持运行 | 持久队列记录 1 个运行、2 个等待，模型槽占用为 1 |
| 一道排队任务达到期限后 | 队列剩 1 个运行、1 个等待，等待时间继续计量 |
| 模型准入失败并退避 | 1 个退避任务，模型槽占用为 0。模型恢复后原任务完成 |
| 关闭接纳后排空 | 接纳关闭为 1，五个队列状态均为 0，最长等待为 0 秒 |
| 任务库暂时移走并恢复 | 快照可用性从 1 到 0 再到 1。中断期间队列样本省略，恢复后重新报告空队列 |

最长等待从当前队列条目的最近一次派发请求开始计时，覆盖等待、退避、待恢复及尚未清理的到期条目。手动派发占用执行槽时，可查 `profiler_scheduler_lane_in_use`。这两项分别来自进程内调度和持久任务库，采样时点略有区别。合成时钟回归还覆盖到期后尚未清理，以及租约过期等待接管的状态。固定标签中没有任务 ID、会话令牌或问题文本。本轮用于排障验证，未新增 GPU 样本。[上版抓取](../agent/p120-evidence/before-expositions.json) · [候选抓取](../agent/p120-evidence/after-expositions.json) · [对照汇总](../agent/p120-evidence/after.json)

```powershell
python agent/p120-evidence/probe.py --root tmp/release-data --output tmp/scheduler-metrics.json --raw-output tmp/scheduler-expositions.json
```
