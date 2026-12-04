# 用登记证据复算评测回执

正式候选验收现在能核对封存工具回执是否来自冻结配置对应的证据库。提供 `--evidence-root` 后，审计会核对索引、实现和证据快照，用记录的实际工具参数重新读取实验、源码和文档，逐项比对数据、引用和目录级拒绝。工具超时、策略拒绝等结果保留在封存轨迹中，并计入未复算的工具事件。检查发现不一致时，返回题目、策略和工具回执序号，便于定位原始输入。[复现手册](../deliveries/profiler-agent/REPRODUCE.md)

| 同一公开 Trace 回执的三份封存副本 | 封存与评分复核 | 登记证据复核 |
| --- | --- | --- |
| 原始公开结果 | 通过 | 通过 |
| 修改引用链接后重建清单 | 通过 | 拒绝 |
| 修改未被题目评分的 kernel 累计时长后重建清单 | 通过 | 拒绝 |

另外复算了 6 份历史服务结果中的 14 条回执，覆盖三源诊断、双 Trace 查询和固定 Qwen3 的网关切换。12 条代表性工具回执覆盖全部 7 个只读工具。一条注入的工具超时在运行故障项记为 1。Windows 与 WSL 汇总一致。[旧版对照](p121-evidence/before.json) · [复算汇总](p121-evidence/after.json) · [三源回执](p111-evidence/live-receipts.json) · [固定模型回执](p118-evidence/live-qwen-receipt.json) · [双 Trace 回执](p119-evidence/after-receipts.json)

用一个虚构运行做私有演练，三种策略的目录拒绝均从实际证据库复算通过。改动拒绝回执后，候选验收命令返回校验失败。只加载封存结果时仍可生成汇总，`--require-candidate-ready` 会记录源证据复算尚待完成。本轮正式独立题、人工盲评、新模型调用和 GPU 新采样均为 0。

```powershell
python agent/p121-evidence/probe.py --root tmp/release-data --prepared tmp/release-preflight --output tmp/registered-receipt-replay.json
```
