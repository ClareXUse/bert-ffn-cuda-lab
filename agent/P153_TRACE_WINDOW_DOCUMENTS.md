# 联合核对 Trace 窗口和指定版本的 Profiler 文档

同一问题指定 RTX 3090 的采集窗口、主机标记和 PyTorch 文档时，Agent 现在读取已登记的窗口审计和所需的文档段落。用旧候选执行同一道问题时，工具读取的是普通 Trace 摘要和文档，模型不可用时请求结束为 `model_unavailable`。新候选在工具侧核验准确的运行、标记、版本和段落，再渲染答复。[原始 Trace 审计](P151_RAW_TRACE_WINDOWS.md) · [PyTorch 2.7 导出文档](https://docs.pytorch.org/docs/2.7/profiler.html#torch.profiler._KinetoProfile.export_chrome_trace)

| 问题 | 结果 |
| --- | --- |
| 独立 FFN 窗口和 PyTorch 2.7 的 `export_chrome_trace` | 查到 15 个关联 kernel，另引用官方导出规则 |
| 编码器窗口、活动选择及导出规则 | 查到 639 个关联 kernel，分别核验两条文档事实 |
| 同题要求 PyTorch 2.6 | 默认资料库给出窗口结果和 2.6 缺证。加入定版 2.6 资料后可核验两部分 |
| 主机标记与运行不匹配 | 保留核验过的文档事实，并指出缺少该标记的窗口证据 |
| 两部分都缺证，或要求两部分都核实且存在缺证 | 返回缺证 |
| 追问报告中的采集原因 | 给出能复核的窗口和文档事实，并保留原因待查 |
| 限制一次工具调用 | 在查询前返回预算耗尽，两部分需要各用一个工具 |

八项定向查询、另一次精确版本补充复测、四次本地 HTTP 请求和五项篡改检查通过。核验结果来自已有 Trace 和已登记的文档段落。测试期间模型端口保持不可用，独立评测尚待外部双人评审。[逐题回执](p153-evidence/audit.json) · [PyTorch 2.7 活动选择文档](https://docs.pytorch.org/docs/2.7/profiler.html#torch.profiler.profile)

```powershell
python agent/p153-evidence/probe.py --root <默认资料库> --expanded <包含PyTorch-2.6的资料库> --http --output tmp/trace-window-documents.json
```
