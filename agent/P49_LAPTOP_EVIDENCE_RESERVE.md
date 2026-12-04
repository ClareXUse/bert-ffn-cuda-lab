# RTX 4070 Laptop 历史诊断证据接入索引

历史 RTX 4070 Laptop 发布已可通过现有只读工具查询。新增 22 条运行记录，其中 18 个计时进程共 1,800 条采样，另有两份 Trace 摘要和两组跨精度记录。新的 SQLite 索引覆盖 89 条运行、75 个计时进程、13,200 条采样。原 100 道公开开发题的题面和标签哈希一致，已有 11 个代表性工具回执也一致。[预检与回执](p49-evidence/preflight.json)

登记核对发布文件哈希、设备、实际源码提交和计时脚本哈希。同一发布的 Trace 与跨精度阶段采用更新后的提交，源码工具按各条记录查找。一个 FFN eager 计时进程记录了工作树有改动。工具能查到其注册元数据和原始文件引用，拒绝用该提交替代工作树源码，也拒绝与干净进程合并比较。跨设备比较被拒绝。[历史实验报告](../reports/round02/4070-validation/REPORT.md) · [核验回执](p49-evidence/preflight.json)

Windows 上的真实 HTTP 实测从注册记录读出编码器 B1/S512、FP32、100 次预热的同步墙钟 P95。eager 与 Graph 的逐进程 P95 中位数分别为 80.2423 ms 和 88.8204 ms，相对变化为 +10.6902%，分母为 eager 的同口径值。此次由 Qwen3 32B 完成一次模型选择，显示值与引用经程序核对。另两次实际 HTTP 分别返回部分 Trace 应答和跨设备拒答，各用一次工具调用。结果保留背景负载、进程间波动和归因限制。[HTTP 回执](p49-evidence/http.json)

Windows 和 WSL 从固定发布分别重建，两端各通过 177 项测试，旧版封存评分也能复算。预检现在识别 9 个登记实验族，新增的编码器与 FFN 实验族没有进入 100 道公开开发题。两族通过证据分组的冻结演练。独立评审仍需自行设计问题并保管题目，实际独立留出题和人工评分均为零。RTX 3090 Windows 和 WSL 的原生基线仍在候选源清单中。[跨平台核验](p49-evidence/verification.json) · [候选证据清单](p48-evidence/additional-public-evidence.json)

```powershell
python -m agent.prepare_demo --offline-docs --doc-cache tmp/doc-cache --output tmp/p49-evidence
python -m agent.release_preflight --root tmp/p49-evidence --output tmp/p49-preflight
```
