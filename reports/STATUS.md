# 当前状态

- 已确认：BERT-base 编码器 FFN、个人 GPU、PyTorch Profiler。
- 已提供：原课程工具、BERT GPU benchmark/profiler 入口、最近秩统计、环境报告。
- 未验证：目标 3090 环境、公开权重下载、GPU 基线、profiler trace。
- 未完成：自定义 CUDA 算子、优化收益、完整模型替换与误差验证。
- 未执行：任何 NCCL 跨卡性能测试。

CPU 单元测试不代表 GPU 验收。后续报告以目标设备实测和 Git commit 为依据。
