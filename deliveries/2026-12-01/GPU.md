# BERT-base FFN：GPU 后续实验

本部分是沟通后确定的 BERT-base FFN 推理分析，使用 RTX 3090 与 PyTorch Profiler。结果见 [日报 GPU 部分](REPORT.md)，相关源码与数据可以单独下载：[GPU 代码与数据包](code-and-data.zip)。该附件不包含 CPU 基础任务，两者分开核对。

## 代码入口

- [run_round2.py](../../scripts/run_round2.py)：固定顺序种子，串行调度独立进程，记录前置负载和全流程 GPU 状态。
- [round2_probe.py](../../scripts/round2_probe.py)：eager / CUDA Graph 计时、FP32/FP16 误差比较、CPU/CUDA profiling。
- [analyze_round2.py](../../scripts/analyze_round2.py)：保留进程差异，汇总 15 个条件。
- [round2_analysis.py](../../scripts/round2_analysis.py)：逐次采样检查、分位数及时间线间隙分析。
- [analyze_ffn_trace.py](../../scripts/analyze_ffn_trace.py)：通过 CPU 启动关联，将 CUDA kernel 对应到 12 层 FFN。
- [profile_utils.py](../../scripts/profile_utils.py)：FFN 范围标记和 profiler 摘要。

## 数据与复现

- [第二轮详细记录](../../reports/round02/3090-validation/REPORT.md)
- [执行计划与每进程统计](../../reports/round02/3090-validation/plan.json)
- [汇总结果](../../reports/round02/3090-validation/analysis.json)
- [检查记录](../../reports/round02/3090-validation/audit.json)

GPU 附件中提供合并的 9,000 条原始计时、45 个进程摘要、15 组比较、五组跨精度误差及 profiling 摘要。解压后先阅读 README.md，再执行 `python verify_data.py`，无需 GPU 即可复算已有统计；重新测量的命令也在包内。模型权重和大型 trace 不附带，trace 文件哈希保留在附件。

当前没有自定义 CUDA 算子。CUDA Graph 的结果用于执行路径对照，不作为算子优化收益；Add + LayerNorm 融合及 torch.compile 对照属于后续计划。
