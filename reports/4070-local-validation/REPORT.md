# BERT-base：4070 Laptop 本机验证

## 已完成的实际工作

设备为 RTX 4070 Laptop 8GB、Windows + WSL2，非家中 RTX 3090。独立环境使用 Python 3.12、PyTorch 2.7.1+cu126、Transformers 4.57.6。模型为公开预训练 BERT-base，revision `86b5e0934494bd15c9632b12f734a8a67f723594`；下载时检查了 safetensors 文件 SHA256。

FP32/FP16 分别覆盖 batch 1/8、sequence 32/128/512、单层真实 FFN/完整编码器；每组两轮各 50 次，共 2400 条实际 GPU 采样。eval/inference_mode，attention=eager，FP32 禁用 TF32；固定种子合成 token，不含分词、H2D、pooler 或任务 head。两个 dtype 的重复前向最大绝对差均为 0，这只证明重复稳定性，不是 FP16 与 FP32 等价性验证。

原始 CSV、汇总和对应源码 commit/环境条件见 `fp32/`、`fp16/`。模型缓存绝对路径在发布的 metadata 中替换为占位符，其他测量字段未改动。大 trace 留在本机 `results/4070-profile-02/`，此处提供哈希清单和小型摘要。

## 初步 profiling 发现

独立 profiling 在 B=1、S=128、FP32 下执行 3 次，检测到实际 CUDA kernel。单层 FFN 的 kernel duration 总和为 572.328 µs，其中：

| 操作 | 三次合计 kernel 时间（µs） | 占该 FFN kernel 总和 |
|---|---:|---:|
| 两次 GEMM | 537.308 | 93.88% |
| GELU | 13.399 | 2.34% |
| LayerNorm | 14.436 | 2.52% |
| 残差 Add | 7.185 | 1.26% |

这是 profiler 采样中的 kernel 时间构成，不是独立 benchmark 延迟，也不是完整编码器 FFN 占比。父子范围和 CPU/GPU 事件有重叠，不能直接相加；`*.kernels.json` 仅汇总 trace 中真正的 kernel 事件。

该配置的原生 Linear 已使用带 bias 的 addmm/GEMM 路径。Bias + GELU 仍可作为 CUDA 开发练习，但拆掉原生 bias 融合后再与人为拆分基线比较，不能证明实际模型优化。下一阶段应比较原生 eager、compile 与候选，按输入规模判断 GEMM epilogue 或残差/归一化融合的收益。

## 数据限制与待解决事项

- FP32 完整编码器 B=8、S=512 的第二轮，50 条样本的 CUDA Event 区间高于同步墙钟区间超过 0.1 ms。随后以同一配置独立进程复测 100 条，未再检出该异常，原因仍未确定；原异常数据保留在 fp32，复测见 timer-recheck。这一异常组不用于计算优化收益。
- 小输入的 P95 有明显尾部波动，笔记本/WSL 结果暂作为工程基线，不作为稳定的服务器性能结论。
- 目前尚无自定义 CUDA kernel，也无原生/候选或跨精度输出误差对照，不报告优化加速倍数。
- 家中 3090 尚待实际接入复测；NCCL 跨卡测试尚未执行。

下一步：先与导师确认融合点，开发保持 BERT 精确 GELU 语义的算子及边界测试，再验证 FFN 和完整编码器收益。
