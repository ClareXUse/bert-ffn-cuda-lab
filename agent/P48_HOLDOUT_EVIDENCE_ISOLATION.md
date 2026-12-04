# 独立评测按登记证据隔离

冻结和正式运行现在都检查登记证据是否跨集复用。检查覆盖同一运行、同批次同登记 `case` 的实验族、同一原始 Trace 哈希和同一登记文档事实。同一实验族包含不同预热、执行模式和进程副本。题面换语言、引用同一运行的不同文件，以及没有 `source_ids` 的缺证标签均可参与核验。措辞相似和未类型化来源重叠保留为人工复核信号。诊断只写到审查端，公开冻结记录仍只有计数和文件哈希。[冻结口径](eval/RUBRIC.md) · [复现入口](../deliveries/profiler-agent/REPRODUCE.md#审查端独立评测)

用同一批七组演练输入对照 P47 和当前实现。旧预检没有提示五组登记证据重用，旧冻结也都放行。新冻结拒绝这五组，放行两组无登记证据重合的对照。其中一组文字近似并共享通用参考，仍留有人工复核提示。Windows 和 WSL 各通过 175 项测试，两平台演练和历史回放结果一致。[逐组对照](p48-evidence/rehearsal.json) · [跨平台核验](p48-evidence/verification.json)

现有索引登记 67 次运行、7 个实验族和 4 个文档事实。100 道公开开发题已覆盖全部 7 个实验族和 4 个文档事实。由目前这些类型化证据继续设计留出题会发生记录层面的复用，预检现在会显式列出覆盖情况。[发布预检](p48-evidence/preflight.json)

另外复核了三份已有、位于当前实验索引之外的历史发布。156 项文件哈希全部匹配，6,600 条计时采样可从原数据复算。抽取的计时和 Trace 摘要哈希在当前登记测量记录中没有匹配。它们可以作为扩充证据的候选，登记时需保留设备、时钟及实验边界。[候选源核验](p48-evidence/additional-public-evidence.json)

| 候选发布 | 文件哈希 | 计时样本 | 实验边界 |
| --- | ---: | ---: | --- |
| RTX 3090 Windows 原生基线 | 29/29 | 2,400 | GPU 计时有效，Profiler 记录缺少 GPU 事件 |
| RTX 3090 WSL 基线 | 30/30 | 2,400 | 单列 CPU/CUDA Trace 和 CUDA Event、同步墙钟两种计时 |
| RTX 4070 Laptop 第二轮诊断 | 97/97 | 1,800 | 存在背景负载波动，结论用于诊断 |

候选源已经公开，仍需接入登记索引。目标中的 40 道独立题须由审查端独立设计和保管，实际收到的独立题与人工评分均为零。本轮锁定原模型和索引指纹，100 道公开题及标签的哈希一致。[候选配置](p48-evidence/evaluation-config.json)

```powershell
python -m agent.release_preflight --root tmp/release-data --output tmp/p48-preflight
python agent/p48-evidence/rehearse.py --output tmp/p48-rehearsal.json
python agent/p48-evidence/check_sources.py --root tmp/release-data --output tmp/p48-source-check.json
```
