# 独立命题资料包的候选校验

当前命题资料包可以正常解包，但按原交付手册操作会被拒绝。复现使用手册中保留的旧 SHA-256 和当前候选的真实 ZIP，命令返回退出码 2。同一个 ZIP 改用当前 SHA-256 后通过。该错误影响独立命题者验证下载的资料。

`--published` 从对应候选仓库的发布清单读取 ZIP 指纹。命令同时检查包内评测配置指纹、证据快照及评分口径。手册和 CI 都使用同一个校验入口。CI 产物中的 `authoring-publication.json` 保留当前下载包和评测配置的指纹，`authoring-handoff.json` 保留离线验证结果。[发布清单](../deliveries/profiler-agent/preflight-manifest.json) · [复现手册](../deliveries/profiler-agent/REPRODUCE.md)

Windows 和 WSL 用真实发布 ZIP 走通了下载后的验证。旧候选 ZIP 和截断的 ZIP 均被拒绝。测试另重封了三种自洽的工件，分别替换评测配置、证据快照和评分口径，三种均被拒绝。使用断开网络和禁用子进程的验证环境也能核对当前包。当前资料包含 73 条运行、七个证据组和六条文档事实，本轮未新增独立题或人工评分。[Windows 验证](p143-evidence/handoff-windows.json) · [WSL 验证](p143-evidence/handoff-wsl.json)

```powershell
python -m agent.holdout_authoring --inspect tmp/downloads/holdout-authoring.zip --published
```
