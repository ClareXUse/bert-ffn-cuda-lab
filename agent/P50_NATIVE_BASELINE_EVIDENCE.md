# RTX 3090 Windows 和 WSL 基线入索引

两套 RTX 3090 原生基线均可通过平台、精度和形状查询。索引新增 48 个计时切片和 4,800 条历史采样。每个平台的每种精度由一个 eager 进程采集，该进程给每种形状测两轮、每轮 50 次。索引现在包含 140 条记录和 18,000 条计时采样。采样数涵盖第二轮、P00 和两套原生基线。[发布预检](p50-evidence/preflight.json)

工具按固定提交读取元数据、原始 CSV 和发表的汇总，每轮分别复算 GPU Event 与同步墙钟的最近秩 P50/P95。输出保留平台、PyTorch 版本、轮次和工作树状态。两套基线未提供匹配的处理组，比较工具拒绝计算跨平台或跨协议加速比。WSL 工作树记录为有改动，源码工具拒绝将提交中的代码当作完整运行源码。[预检回执](p50-evidence/preflight.json)

真实 HTTP 实测不提供运行 ID，经平台、精度和形状定位 B1/S128 编码器 FP32 数据。Windows 第 1 轮的同步墙钟 P95 为 **5.6869 ms**。WSL 两轮 GPU Event P95 分别为 **5.0954 ms** 和 **4.7657 ms**。两道请求各调用一次 Qwen3 32B，三个数值均通过绑定时钟和轮次的程序复算。另四道请求核对了 WSL 部分 Trace 应答、Windows CUDA Trace 缺证、跨平台比较拒绝和未登记 P99 的拒绝。[HTTP 实测](p50-evidence/http.json)

WSL 公开摘要可核验编码器的 639 个 Kernel 事件和 FFN 的 15 个事件，以及各自累计时长。发布件只有摘要和原始 Trace 哈希，区间并集与空档缺少可核验数据。Windows 保留了一次有 CPU 活动、零 CUDA 事件的 FFN 采集失败记录。上述采集状态和证据缺口能通过只读服务核对。[原 Windows 基线](../reports/home-3090-windows-20261201/REPORT.md) · [原 WSL 基线](../reports/home-3090-wsl-20261201/REPORT.md)

Windows 和 WSL 分别重建索引，各通过 182 项测试。100 道公开题、原有 11 个代表回执和 RTX 4070 诊断回执与上一版一致。原生数据按平台精度文件与 Profiler 发布归为 **6 个证据组**，这些组没有进入公开开发题。同一 CSV 的不同形状会被冻结门槛识别为证据复用。独立留出题和人工评分均为零。[跨平台核验](p50-evidence/verification.json)

```powershell
python -m agent.prepare_demo --offline-docs --doc-cache tmp/doc-cache --output tmp/p50-evidence
python -m agent.release_preflight --root tmp/p50-evidence --output tmp/p50-preflight
python -m unittest agent.tests.test_native_baseline agent.tests.test_eval_freeze
```
