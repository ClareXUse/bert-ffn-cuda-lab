# 请求冲突与澄清回执

一道对照题要求比较 PyTorch 2.5 和 2.7，但请求参数将检索范围限制在 2.7。旧版返回了 2.7 的证据，并把任务标为 `answered`。候选版在检索前识别冲突，提示需要确认 `docs_version`，同时返回题面要求的两个版本和实际传入的版本。

| 场景 | 客户端收到的澄清信息 |
| --- | --- |
| 三种 PyTorch 文档版本冲突 | `document_version`，含题面要求与实际传入的版本。 |
| 题面要求的实验批次与参数冲突 | `cohort`，含题面要求与实际传入的批次。 |
| 两种时钟和两个分位数缺少对应关系 | `timing_clock`，含需要配对的时钟和分位数。 |

五种请求均以 `insufficient_evidence` 结束，工具调用和模型调用均为 0。对照旧版，三个版本冲突合计减少 8 次工具调用和 12 次模型调用。另用版本一致的 PyTorch 2.7 请求作对照，两版均调用工具和模型各 2 次并正常作答。两版固定使用 Qwen3 32B 和同样的任务预算，工具回执均按登记数据核对。[旧版逐题轨迹](p141-evidence/before.zip) · [候选版逐题轨迹](p141-evidence/candidate.zip) · [候选版复算](p141-evidence/candidate-summary.json)

Windows 与 WSL 的 HTTP/SSE、CLI 和离线核验结果一致。每个平台分别验证了五条真实服务回执和 20 次回执篡改，篡改均被拒绝。离线核验从原始题目和参数重建澄清字段，公开诊断仅给出澄清类型。审查包继续按原题校验旧批次冲突记录，并核对新回执的结构化内容。此前发布的 153 份开发题轨迹仍能按原有评分复算。本轮无新增 GPU 采样，独立盲评仍待执行。[Windows 复测](p141-evidence/http-windows.json) · [WSL 复测](p141-evidence/http-wsl.json) · [服务约定](P09_SERVICE.md)

```powershell
python agent/p141-evidence/live.py --root tmp/release-data --replay agent/p141-evidence/candidate.zip --output tmp/scope-clarification-candidate.json
python agent/p141-evidence/probe.py --root tmp/release-data --output tmp/scope-clarification-http.json
```
