# 在 Agent 查询中核对 Trace 采集窗口

Agent 的 `summarize_trace` 增加了 `view=window`。调用绑定已登记的运行 ID，可指定该 Trace 中的主机标记，例如 `bert.layer.11.ffn`。服务读取发布的精简审计，核对审计与原清单的哈希和大小，再验证查询投影。返回值附审计和原始 Trace 清单两条引用。三个归档运行可以通过此入口查询。[原始复算说明](P151_RAW_TRACE_WINDOWS.md) · [运行登记和摘要哈希](trace-window-pins.json)

| 已登记的 Trace 或标记 | 对应标记内的提交所关联的 kernel | 与该主机标记重叠 | 在该标记结束时或之后启动 |
| --- | ---: | ---: | ---: |
| RTX 3090 WSL，编码器 | 639 | 585 | 54 |
| RTX 3090 WSL，编码器第 12 层 FFN，`bert.layer.11.ffn` | 15 | 0 | 15 |
| RTX 3090 WSL，独立 FFN | 15 | 0 | 15 |

编码器和独立 FFN 文件中记录的 kernel 均落在各自的采集窗口内。Windows 失败采集有 78 个 CPU 算子事件，GPU 执行窗口缺失。错误运行和标记组合、未登记的层级会返回缺证；追问提前结束的原因时，服务返回窗口记录和仍需的证据。结果仅覆盖已登记的 Trace，判断采集遗漏或定位原因仍需当次运行配置及对照。[回放结果](p152-evidence/audit.json)

七项定向查询各调用一次只读工具。四项通过本地 HTTP 服务并在模型不可用时到达终态。四种答复或回执篡改均被离线回放拒绝，另验证了文件篡改、非法参数和缺失审计。定向查询使用已有 Trace 资料，独立评测尚待外部双人审阅。

新候选的证据库包含新增的审计登记。重放历史模型答复时，CI 用旧版准备程序重建当时的证据库，再与封存配置核对。

```powershell
python agent/p152-evidence/probe.py --root <已重建的证据目录> --http --output tmp/registered-trace-window.json
```
