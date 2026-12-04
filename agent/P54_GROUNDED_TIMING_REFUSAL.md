# 未登记计时指标的证据回执

已明确范围的 eager 与 Graph 请求缺少所问计时指标时，固定流程和 Agent 都会先核对实际比较回执。应答指出原请求的时钟或指标、分位数，以及配对结果中可核验的字段。拒答结构记录原比较事件及两条代表运行 ID。回放从原请求和回执重建这段内容，拦截换批次、换计时口径和删改回执的记录。[公开验证](p54-evidence/development-audit.json)

对配对的编码器 B1/S128 FP16、预热 100 次，已登记 GPU Event P50/P95 及同步墙钟 P50/P95。请求 GPU Event P99 或端到端请求 P95 时，响应列出这些可用字段并说明缺口。固定流程与 Agent 共四份缺证应答，每份执行两次只读工具调用，模型调用为零。同步墙钟 P95 与混合 Trace 部分应答的四份对照全部通过。历史标注仍用于复算 P53 的结果。[封存开发回执](p54-evidence/development/result-manifest.json)

HTTP 两道请求均通过 SSE 收到终态，任务查询返回结构化缺证证明，Windows 与 WSL 的公开复算和 HTTP 摘要一致。两平台各通过 190 项测试。本轮处理单一指标、可定位成对运行的请求。跨多个口径或分位数的组合查询沿用现有处理。正式独立留出题与人工评分均为零。[HTTP 记录](p54-evidence/http.json) · [跨平台核验](p54-evidence/verification.json)

```powershell
python agent/p54-evidence/audit_development.py --output tmp/p54-development.json
python agent/p54-evidence/probe_http.py --root tmp/release-data --workdir tmp/p54-http --output tmp/p54-http.json
```
