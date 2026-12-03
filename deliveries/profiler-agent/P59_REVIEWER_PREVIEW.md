# Profiler Agent 审查预览

安装锁定依赖并取得登记的 Git 对象后，一条命令生成可复核的服务预览。命令启动临时回环服务，验证 HTTP 与 MCP 的计时和文档结果一致、跨会话访问返回 404，以及 SSE 断线续读与取消。命令结束时停止此次启动的服务。[复现入口](REPRODUCE.md#一次运行审查预览)

默认预览从登记素材重建实验、源码和文档索引，导出 100 道公开开发题的预检包。实际运行两道无需模型生成的 HTTP 任务。第一道从真实比较回执说明 GPU Event P99 缺证，第二道从 WSL Trace 返回 639 个 Kernel 事件并指出缺少区间并集，两道都保存了完整工具结果和 SSE 终态。[样例回执](../../agent/p59-evidence/examples/)

Windows 在干净检出中实际下载固定版本的 PyTorch 页面并完成预览。WSL 在另一个干净检出中从已验证文档缓存重建，两端的候选配置、100 道题和代表工具回执一致。另在 Windows 启用本机固定的 Qwen3 32B，确实进行一次生成，从实验、源码和 PyTorch 2.7 文档核对 P00 计时问题。[复核汇总](../../agent/p59-evidence/verification.json)

生成的 `PREVIEW.md` 提供结果与回执入口，`preview.json` 绑定证据指纹和回执哈希。HTTP 与 MCP 检查和三源演示使用明确的公开场景。独立留出题和人工评分仍为零。

```powershell
python -m agent.reviewer_preview --output tmp/reviewer-preview
python -m agent.reviewer_preview --evidence tmp/release-data --with-model --output tmp/reviewer-preview-model
```
