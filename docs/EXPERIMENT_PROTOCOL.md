# BERT FFN 实验口径

## 模型与输入

- 公开预训练 `google-bert/bert-base-uncased`；revision 写入每次 metadata，使用相同权重比较。
- 推理模式：`eval()` + `inference_mode()`，不含训练、梯度或任务 head。
- 默认 eager attention；与 SDPA 的结果分开记录，候选与基线保持同配置。
- 输入使用固定种子合成 token、全有效 mask。此实验测模型计算，不测 tokenizer、CPU 数据处理或 H2D，也不报告 NLP 任务准确率。
- FFN 取指定层 attention 输出作为残差输入，来源是真实 BERT 前向；输出包含两次 Linear、GELU、残差与 LayerNorm。

## 比较范围

1. 算子级：将选定的 CUDA 融合候选与相同语义的 PyTorch 参考比较，覆盖尾块和 dtype 边界。Bias+GELU 可用于基础练习，实际融合点依据 profiling 选择。
2. FFN 级：真实权重的完整前馈模块；基线保留 PyTorch 的 Linear，不人为拆除原有 bias 融合。
3. 编码器级：完整 12 层 BERT，不含 pooler。模块优化不保证整体有相同比例收益。

当前脚本覆盖 FFN 与编码器的原生基线，并检查重复执行一致性。CUDA 候选接入后，另测其与参考实现的输出误差。

## 计时与 profiling

- 每配置预热 10 次，两轮各 50 次。轮次是同进程复测，不称为独立进程实验。
- 每次 CUDA Event 起止间记录 stream 时间，并单独记录同步墙钟时间。Event 区间可能包含 CPU 提交造成的 GPU 空隙，不等同于 kernel duration 总和。
- 测量前与每次结束同步，清晰隔离单次延迟；此口径不代表流水吞吐。tokens/s 由 batch×sequence/P50 推导，仅作为固定 workload 指标。
- FFN 前置 hook 捕获和正确性检查在计时外；性能采样不装逐层 hook、不启用 profiler。
- 单独开启 profiler 时为每层 FFN 加范围标签，输出 CPU/CUDA trace 和小型算子摘要。标记范围及父子事件重叠，不能把它们的 inclusive 时间直接相加。
- 使用 CUDA trace 的 kernel 活动检查，缺少 CUDA 活动则失败，不能以 CPU-only trace 验收。
- PyTorch Profiler 用于定位；最终数值用非 profiler 的独立采样。FP32 默认禁用 TF32，FP16 独立测量。

## 复现与结论

记录硬件、系统、驱动、库版本、源码 commit/是否 dirty、模型 revision、输入、命令和计时边界。4070 Laptop 与 3090 分开命名，结果不得混用。笔记本供电、功耗和温度状态会影响结果；尽量接电、停止下载/安装后复测，不随意更改全局硬件设置。

不预设加速倍数。若候选未优于原生或 compile，仍报告原因、误差、退化形状和可用边界。单卡上不宣称完成跨卡 NCCL 分析。
