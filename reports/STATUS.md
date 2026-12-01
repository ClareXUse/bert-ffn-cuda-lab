# 当前状态

- 已确认：BERT-base 编码器 FFN、个人 GPU、PyTorch Profiler。
- 已完成：原课程 CPU 基线两轮 400 条样本、汇总脚本及第一周报告。
- 已验证：本机 4070 Laptop 的预训练 BERT-base CUDA 执行、FP32/FP16 各 1200 条采样、真实 CUDA profiler trace 与逐层 FFN 范围。
- 已复测：FP32 最大输入出现 50 条跨计时器异常；独立进程 100 条复测未复现，原因尚未确定。原始数据保留，异常组不用于收益结论。
- 已验证：家中 RTX 3090 Windows 独立环境，预训练 BERT smoke、FP32/FP16 各 1200 条采样及 i9-13900KF 原课程 CPU 两轮 400 条；完整采样、汇总复算、重复误差检查通过，未检出跨时钟异常。
- 已通过：合并两端工作后共 15 项统计、采样完整性、kernel 摘要和 trace 验收单元测试。
- 尚未通过：3090 的 CUDA profiler。Windows PyTorch 2.5.1 实际 trace 缺少 CUDA kernel，失败记录已保留；WSL 3.0.5 已安装，组件需重启生效，Ubuntu 尚未注册。用户明确暂不重启。
- 未完成：自定义 CUDA 算子、优化收益、完整模型替换与误差验证。
- 未执行：任何 NCCL 跨卡性能测试。

报告入口：`week01-cpu-8945hs-wsl/REPORT.md`、`4070-local-validation/REPORT.md`、`home-3090-windows-20261201/REPORT.md`。4070 与当前 3090 的操作系统及依赖版本不同，不用于计算硬件性能比；3090 的 CUDA profiling 验收仍待完成。
