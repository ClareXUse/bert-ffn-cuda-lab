# 澄清后的 PyTorch 版本对照

运行端收到文档版本冲突后，调用方可清除单版本限制并重新提交。对两道要求分别说明各版本行为的中英文题，旧版已查到 PyTorch 2.7 的登记证据，但最终仅显示证据不足。候选版返回有引用的 2.7 事实，并在回执中指出 2.5 或 2.6 缺少登记文档。当前官方资料库登记的是 PyTorch 2.7，已有证据只能支持该版本的结论。

| 固定 Qwen3 32B 的复测场景 | 旧版 | 候选版 |
| --- | --- | --- |
| 分别回答 PyTorch 2.5 与 2.7 的 Profiler 活动选择 | 缺证终态，未指出缺失版本 | 部分回答，核验 2.7，标明 2.5 缺证 |
| 中文请求分别回答 PyTorch 2.6 与 2.7 的同一事实 | 缺证终态，未指出缺失版本 | 部分回答，核验 2.7，标明 2.6 缺证 |
| 请求核对资料库均未登记的 PyTorch 2.5 与 2.6 | 缺证终态，未指出缺失版本 | 缺证终态，分别记录两个缺证版本 |
| 单版本对照 | 2.7 正常答复，2.5 缺证 | 两个终态一致 |

三道跨版本题在两版中均发出六次登记文档查询。候选版将模型调用从合计七次降至零。对明确要求两版均核验成功的请求，只返回缺证状态和覆盖回执。每次查找按题面确切版本分开执行，缺证状态区分版本未登记、未命中段落及段落存在但事实无法通过核验。逐项回执记录对应的查询序号。[两版逐题结果](p142-evidence) · [候选版复算](p142-evidence/candidate-summary.json)

Windows 和 WSL 实际走通了澄清、重新提交、HTTP/SSE、客户端日志与离线核验。注入单版本查询超时后结果保留为工具故障。执行中断后重用首条保存的查询回执，最终返回两条回执。两平台均拦截五种回执篡改，并验证查询预算不足时保存明确的失败原因。此流程覆盖两至四个明确版本及一个已登记文档事实。本轮无新增 GPU 采样，独立盲评仍待执行。[Windows 验证](p142-evidence/http-windows.json) · [WSL 验证](p142-evidence/http-wsl.json)

```powershell
python agent/p142-evidence/live.py --root tmp/release-data --replay agent/p142-evidence/candidate.zip --output tmp/document-version-candidate.json
python agent/p142-evidence/probe.py --root tmp/release-data --output tmp/document-version-http.json
```
