# 两份 Profiler Trace 的逐运行核验

明确指定两个运行 ID，请求分别取同一组指标时，Agent 从各自登记的摘要读取所问字段。输出逐运行显示，引用保持绑定到原摘要、kernel 列表和元数据。一份摘要缺失时，答复保留另一份已核验的数据，并注明哪一个运行缺少所求证据。请求推断加速或给出未识别指标时，仍按通用诊断流程处理。

| 同一固定 Qwen3 32B 环境与公开对照题 | 上版 | 候选 |
| --- | ---: | ---: |
| 两份摘要齐全，字段和引用均匹配 | 0/2 | 2/2 |
| 一份摘要缺失，保留另一份的指标 | 0/1 | 1/1 |
| 三题合计模型生成次数 | 8 | 0 |
| 三题合计工具调用次数 | 6 | 6 |

上版两道可回答题均取到了两份摘要，但把累计时间或空档等未请求字段一并返回。候选仅返回所问的 kernel 事件数，或事件数与区间并集。缺证题中的 `045` 是精度检查运行，登记库没有对应的 Profiler 摘要。另一份摘要的 639 个 kernel 事件可以独立回答。这些数字来自已有记录，属于各次 Trace 的观测。[上版回执](p119-evidence/live-before-receipts.json) · [候选回执](p119-evidence/after-receipts.json)

Windows 与 WSL 复跑三条 HTTP/SSE 任务，答复与固定取证流程一致。预检核对两个运行的目标字段及缺证范围。离线重放拒绝交换两份运行的数值，也拒绝将缺证指向另一份工具回执。注入超时后只记录未核验，只有一项工具预算时在读取前停止。三题为定向公开开发对照，使用已进入现有开发集的历史证据。正式独立评测和新增 GPU 采样均未在本轮执行。[前后对照汇总](p119-evidence/live-before.json) · [候选核验](p119-evidence/live-after.json)

```powershell
python agent/p119-evidence/probe.py --root tmp/release-data --require-passing --service --output tmp/paired-trace-replay.json --raw-output tmp/paired-trace-receipts.json
```
