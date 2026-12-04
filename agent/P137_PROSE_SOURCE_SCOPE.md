# 仅凭题面确定取证范围

Profiler Agent 可以从题面识别两种明确的多源请求。第一种要求对指定协议、实验条件和 GPU Event P50 同时核对计时、源码及 PyTorch 2.7 文档。第二种要求读取指定的 Trace，并核对单一版本的官方文档。此规则针对未单独提供来源种类的请求。调用方提交的批次或文档版本与题面冲突时，任务在调用工具前指出冲突。报告保留提交参数和从题面识别的范围，离线核验可重建后者。

| Qwen3 32B 仅收到题面 | 旧版 | 候选版 |
| --- | --- | --- |
| P00 编码器 B1/S128 FP16、100 次预热 | 给出计时，缺少源码及文档 | 给出同批 eager 和 Graph 的 P50、eager 分母、采样顺序及文档机制 |
| 旧协议 FFN B1/S128 FP32、100 次预热 | 查询到错误批次后以证据不足结束 | 核对旧批次及两种路径的采样差异，引用 PyTorch 2.7 |
| 指定 Trace 与 PyTorch 2.5 | 返回证据不足。中间版本一次只返回 Trace 计数，遗漏文档缺口 | 确认 PyTorch 2.5 来源缺失，保留带版本的工具回执 |
| 三道题的确定性门槛 | 1/3 | 3/3 |
| 模型调用 / 工具调用 | 7 / 6 | 2 / 13 |

另用同一固定模型两次运行 12 道带结构化参数的公开题。两轮中 Agent 均通过 12/12，固定工作流均通过 10/12。固定工作流在两道要求保留部分结果的双协议计时题上没有查询登记数据，Agent 各读取两批数据并保留可复算的 P50 或 P95。两者的差异来自取证路径。这组题的 6 道完整回答、4 道部分回答和 2 道拒答来自已发布开发集，每题轮转策略顺序。结果只支持在这组已知题上的对照。

Windows 和 WSL 的 HTTP/SSE 演练核对了四份结论或缺证结果及两项范围冲突，含一条中文问题。演练替身负责选择已核验陈述，工具读取登记资料。两边的汇总逐字节一致，拒绝八次范围篡改。五份真实模型运行共 57 个逐题单元，187 条工具回执全部回源复算一致。两份版本的源指纹各绑定对应实现，原始结果和中间失败均留存。新增 GPU 性能采样和独立盲评均为 0。[真实模型原始回执](p137-evidence/live.zip) · [逐题复算](p137-evidence/live-audit.json) · [接口演练](p137-evidence/http-wsl.json)

```powershell
python agent/p137-evidence/audit_live.py --root tmp/release-data --output tmp/question-scope-live.json
python agent/p137-evidence/probe.py --root tmp/release-data --output tmp/question-scope-http.json
```
