# 工具故障终态和查询恢复

单工具超时且任务总预算仍充足时，旧版返回 `insufficient_evidence` 和 CLI 退出码 0。候选版在证据核验因未解决的工具故障而中止时返回 `failed` 和退出码 4。答复记录故障类型、工具名和原始轨迹位置。离线核验器从工具回执和 SSE 事件重建故障，并检查后续是否已对同一调用拿到登记结果。

| HTTP、CLI 与离线实测 | 候选结果 |
| --- | --- |
| 单个 Trace 查询超时 | `failed / tool_timeout`，没有生成缺证证明 |
| 比较两个 Trace，第二个工具子进程以状态 7 退出 | `failed / tool_failed`，第一个 Trace 的工具回执仍可复算 |
| 工具报告繁忙 | `failed / tool_busy` |
| 请求的 SM occupancy 在登记 Trace 中缺失，查询正常结束 | `insufficient_evidence`，缺证证明可复算 |
| 首次文档查询超时，替代查询成功 | `answered`，引用 PyTorch 2.7 文档 |

Windows 旧版的三个工具故障均以退出码 0 结束。候选版在 Windows 和 WSL 上保持相同分类。每个平台的三份新失败回执均拒绝错误的轨迹位置及被更改的失败原因，三份历史回执仍可读取。超时和崩溃使用回环子进程注入，繁忙使用工具错误注入，替代查询的模型行为由脚本驱动。工具检索使用登记实验与固定文档快照。本轮没有新增 GPU 性能采样或独立盲评。[旧版 Windows 回执](p132-evidence/before-windows.json) · [候选 Windows 回执](p132-evidence/after-windows.json) · [候选 WSL 回执](p132-evidence/after-wsl.json)

```powershell
python agent/p132-evidence/probe.py --root tmp/release-data --legacy agent/p132-evidence/before-windows.json --output tmp/operational-tool-receipts.json
```
