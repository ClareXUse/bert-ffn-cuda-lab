# 任务终态与公开诊断回放

诊断命令可直接读取终态任务 API JSON、持久客户端输出和便携任务回执。公开诊断分别保存任务终态和运行时回答状态。模型错误、工具超时、执行到期和其他预算耗尽会按任务保存的状态显示为 `failed`。便携回执还会核对 SSE 终态、任务范围和工具回执。原始运行结果的回放继续提供答案级状态，现行评分仍按停止原因拦截运行失败。

| 离线复测 | 旧版诊断 | 候选诊断 |
| --- | --- | --- |
| 工具次数、上下文或执行时间耗尽，工具超时，模型 HTTP 错误 | 五个任务 API JSON 均被解释为证据不足 | 五个失败终态均与任务一致，各保留一条工具回执 |
| 调度已用尽重试，或在重试时取消 | 无法回放 | 读取已保存的检查点，各保留一条可见工具回执。整题耗时未知 |
| 启动前取消，或队列等待到期 | 无法回放 | 保留各自终态。执行轨迹和指标均记为不可用 |
| 登记证据不足，或替代查询取得有效引用 | API JSON 可回放 | 状态与原任务一致。成功对照保留一条引用 |
| 旧版已经落盘的预算结果 | 保留历史状态 | 仍按保存时的状态读取 |

Windows 和 WSL 的 11 个封存任务共核对了 33 份公开诊断，三种输入的终态一致。另用本地任务库复现队列到期，任务所有者可回放，另一会话无法读取。更改任务状态、检查点工具次数和 SSE 终态会被拒绝，重新计算文件内哈希也无法通过事件一致性检查。输出不会包含提示词、模型答复或引用原文。测试采用已封存的真实工具回执及回环服务故障注入，本轮新增模型生成、GPU 跑分和独立留出题均为 0。[旧版复算](p136-evidence/before-windows.json) · [候选 Windows](p136-evidence/after-windows.json) · [候选 WSL](p136-evidence/after-wsl.json)

```powershell
python -m agent.observability --receipt tmp/task-client-result.json --output tmp/public-task.json
python -m agent.observability --receipt tmp/portable-task.json --output tmp/public-verified-task.json
python agent/p136-evidence/probe.py --compact tmp/release-preview/portable-tasks --output tmp/public-terminal-replay.json
```
