# 失败采集与成功 Trace 的并排核验

旧版并排查询只报告 WSL 的 Trace 指标，对 Windows 返回缺少摘要。候选版在请求包含 kernel 事件数时，改从 Windows 采集清单取得失败记录，同时从另一运行的摘要提取所需指标。仍使用两次登记工具查询，服务在模型端点不可用时也能回答。[Windows 采集清单](https://github.com/ClareXUse/bert-ffn-cuda-lab/blob/634b98ba93677284c184c7aabc25cd11716f7eb4/reports/home-3090-windows-20261201/profile-native-failed/trace-manifest.json) · [WSL 采集清单](https://github.com/ClareXUse/bert-ffn-cuda-lab/blob/634b98ba93677284c184c7aabc25cd11716f7eb4/reports/home-3090-wsl-20261201/profile/trace-manifest.json)

| 复测请求 | 候选结果 |
| --- | --- |
| 按 Windows、WSL 顺序读取 FP32 FFN 的事件数 | Windows 的失败采集记录为 0 个 CUDA kernel 事件。WSL 成功摘要报告 15 个。 |
| 用中文按相反顺序读取事件数和累计 kernel 时长 | WSL 返回 15 个及 340.755 微秒。Windows 给出失败采集记录，并保留时长缺证。 |
| 只请求累计 kernel 时长 | WSL 返回 340.755 微秒，Windows 标记缺少摘要。 |
| 将第二次运行换为 WSL 编码器 | 第二次运行返回 639 个，仍引用各自指定的运行。 |

Windows 的 0 进入 `capture_observation`，表示该次失败采集记录到的事件数。只有可用摘要中的记录才进入可核验 GPU 指标列表。该并排回答保持 `partial_answer`，评分器拒绝把 Windows 的 0 当作有效 GPU 指标。Windows 和 WSL 的回执一致，三条实际 HTTP/SSE 查询通过。离线重放拒绝五种篡改，查询超时也单独标为工具故障。本轮复用了历史采集，无新增 GPU 样本或独立评分。[旧版对照](p146-evidence/before.json) · [候选对照](p146-evidence/probe-wsl.json)

```powershell
python agent/p146-evidence/probe.py --root tmp/release-data --http --output tmp/native-capture-pair.json
```
