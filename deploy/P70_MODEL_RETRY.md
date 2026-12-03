# 模型准入失败后的自动续跑

客户端在首次入队时用 `POST /v1/tasks/{task_id}/resume?retry_model=true` 开启自动续跑。模型连接失败、超时、其他模型占用或模型暂未安装时，任务按 1、2、4 秒安排最多三次自动尝试。任务库保存尝试次数和截止时间，重启后可继续调度。等待占用原队列配额，调度器允许其他可运行的任务先完成。

原执行预算从首次开始计时，包括退避。到达预算或尝试上限时，任务退出队列，分别记录 `time_budget_exhausted` 或 `model_retry_exhausted`。任务详情保留已取得的工具回执，SSE 的 `model_retry_scheduled` 记录故障原因、尝试序号、计划时间和截止时间。监控汇总可查询已安排和仍在等待的自动重试数量。

| Windows 回环 HTTP/SSE 对照 | 观察结果 |
| --- | --- |
| 旧版在模型恢复后重启 | 原任务仍在等待手动恢复 |
| 候选版在模型恢复后重启 | 同一任务自动完成，复用唯一一次取证，只发出一次生成请求 |
| 模型持续不可用 | 三次退避后终止，另一份证据任务在最后一次重试前完成 |
| 等待预算到期或取消 | 释放队列位置，保留已有回执 |
| 模型 digest 不符 | 保留具体原因供人工处理 |
| 实际调用生成接口后返回 502 | 原任务结束，未安排新的自动准入重试 |

实测用回环模型替身控制故障，工具读取真实历史 Profiler 记录。普通任务可沿用手动恢复。该路径不改写原任务的时间预算，也不改变模型生成本身的重试参数。Linux CI 用相同步骤核验。[Windows HTTP/SSE 回执](../agent/p70-evidence/windows-model-retry.json)

```powershell
python -m agent.model_retry_probe --root <prepared-evidence> --output tmp/model-retry.json
```

提供旧检出时可加 `--workdir <baseline-checkout> --baseline`，核对手动恢复对照。
