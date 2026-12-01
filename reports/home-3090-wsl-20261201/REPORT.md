# RTX 3090 上的 BERT-base 推理基线与 FFN 分析

2026-12-01

本次在家中 RTX 3090 上完成了 BERT-base 的 FP32、FP16 推理基线，并在 WSL2 中采集了 CUDA trace。B=1、S=128、FP32 时，12 层 FFN 占编码器 kernel 累计时间约 40.30%；独立单层 FFN 的 GEMM 占比为 90.75%。后续优化需要保留原生 Linear 的性能，先验证融合方案能否减少其余操作的开销。

## 实验设置

设备为 RTX 3090 24GB，系统为 Ubuntu 26.04.1/WSL2，使用 Python 3.12.16、PyTorch 2.7.1+cu126 和 Transformers 4.57.6。模型采用公开预训练 BERT-base，设置为 eval/inference_mode、eager attention，FP32 关闭 TF32。

输入是固定种子的合成 token，mask 全部有效。覆盖 batch 1/8、序列长度 32/128/512，分别测单层 FFN 和编码器；每组在同一进程中测两轮，每轮 50 次，FP32、FP16 各 1200 条采样。FFN 输入从模型实际前向中取得，测量包括两次 Linear、GELU、残差和 LayerNorm。编码器测量包括 embedding 和 12 层编码器，分词、H2D、pooler、任务 head 和模型加载均在范围之外。

## 延迟结果

下表为 B=1、S=128 第一轮 50 次采样的结果，单位 ms。P50/P95 使用最近秩分位数。CUDA Event 与同步墙钟分别计时，profiling 单独运行；完整两轮数据见 [FP32](fp32/) 和 [FP16](fp16/)。

| dtype | scope | GPU P50 | GPU P95 | 同步墙钟 P50 |
|---|---|---:|---:|---:|
| fp32 | encoder | 3.2338 | 5.0954 | 3.5518 |
| fp32 | ffn | 0.1083 | 0.1094 | 0.2034 |
| fp16 | encoder | 2.4934 | 4.2455 | 2.7704 |
| fp16 | ffn | 0.0532 | 0.0549 | 0.1367 |


两种精度下的重复前向最大绝对误差均为 0。这项检查说明同一配置下输出重复一致，跨精度误差和融合算子的等价性还需要单独验证。

## FFN 时间花在哪里

在 B=1、S=128、FP32 下单独采集 3 次调用。编码器 trace 包含 639 个 kernel，累计时间为 10188.112 µs，其中 12 层 FFN 合计 4105.734 µs，占 40.30%。该占比的分母是 kernel 时长之和，并未消除并发重叠，因此不能用作端到端延迟占比。

独立单层 FFN trace 共 15 个 kernel，时间构成如下：

| 操作 | kernel合计 µs | 占比 |
|---|---:|---:|
| GEMM | 309.220 | 90.75% |
| GELU | 9.541 | 2.80% |
| LayerNorm | 14.471 | 4.25% |
| Add | 7.523 | 2.21% |


GEMM 占用了大部分 kernel 时间。原生 Linear 已使用包含 bias 的 addmm/GEMM 路径，所以后续比较应保留这一基线。把 bias 拆出来再做 Bias+GELU 融合，可以用于练习算子实现，但不能据此判断真实 BERT 模块获得了收益。

下一步评估 GEMM epilogue 融合及残差 Add+LayerNorm 两类候选，分别比较算子、FFN 和完整编码器的误差与延迟。目前尚未实现自定义算子，也没有优化加速比。以上分析只覆盖一个小配置，其他形状还需继续采集。

采样在下载和安装结束后执行，桌面应用仍在运行，P95 存在波动。CUDA Event 区间也可能包含 CPU 提交间隙，因此这里的延迟与 profiler 中的 kernel 累计时间采用不同口径。

## 逐层结果与复现记录

kernel 先通过 correlation 与 External id 关联到 CPU cuda_runtime 启动事件，再归属到同线程的 `bert.layer.N.ffn` 范围。639 个 kernel 的启动关联均唯一，12 层标记各出现 3 次。该方法按启动关联处理异步执行，避免直接将 GPU 时间戳套入 CPU 范围；重叠父子事件的 inclusive 时间也不累加。

| 层（从0起） | 调用数 | kernel数 | 合计 µs | 每次调用 kernel合计均值 µs |
|---:|---:|---:|---:|---:|
| 0 | 3 | 15 | 340.822 | 113.607 |
| 1 | 3 | 15 | 342.332 | 114.111 |
| 2 | 3 | 15 | 341.145 | 113.715 |
| 3 | 3 | 15 | 342.551 | 114.184 |
| 4 | 3 | 15 | 342.297 | 114.099 |
| 5 | 3 | 15 | 344.729 | 114.910 |
| 6 | 3 | 15 | 340.442 | 113.481 |
| 7 | 3 | 15 | 343.768 | 114.589 |
| 8 | 3 | 15 | 339.126 | 113.042 |
| 9 | 3 | 15 | 345.946 | 115.315 |
| 10 | 3 | 15 | 339.096 | 113.032 |
| 11 | 3 | 15 | 343.480 | 114.493 |


- 运行源码：`2d52d5813ce86f6b9782c00c782ef14d2e2cd21e`；metadata 保留 `source_dirty=true`：运行目录存在未跟踪的 models/results 符号链接，分别复用固定权重与输出位置。benchmark 脚本 SHA256 与该 commit 一致，保留原始 dirty 标记。
- 模型 revision：`86b5e0934494bd15c9632b12f734a8a67f723594`；预训练 safetensors 的 SHA256 重新校验通过。
- Python 3.12.16，PyTorch 2.7.1+cu126，Transformers 4.57.6；41 项依赖按 4070 冻结清单安装，uv pip check 通过。Ubuntu 和 Python 补丁版本等系统条件各自记录。
- FP32/FP16 各 1200 条采样：六形状 × FFN/encoder × 两轮各50。重复前向误差均为0，覆盖/唯一性/summary复算通过，跨时钟异常均为0。
- Linux 环境原15项测试通过；新增6项 trace 归属测试，合计21项。
- 小配置 B=1/S=128/FP32：单层 FFN trace 为15个 kernel，encoder trace 为639个 kernel，均有CPU活动。每份 trace 包含3次调用。


Windows 原生基线与缺少 CUDA 活动的 trace 保存在 [Windows 报告目录](../home-3090-windows-20261201/)。Linux 与 Windows 结果分开记录，当前未计算跨平台或跨硬件加速比。

`run_wsl_validation.sh` 保存复现流程，默认写入新目录，运行参数以 metadata 为准。逐层分析命令：

```bash
python scripts/analyze_ffn_trace.py results/home-3090-wsl-20261201/profile/encoder-float32-b1-s128.trace.json --out results/home-3090-wsl-20261201/profile/encoder-ffn-attribution.json
```


大 trace 位于执行机器的 `results/home-3090-wsl-20261201/profile/`，文件名、大小和 SHA256 见 `profile/trace-manifest.json`。发布文本使用 LF 换行，`artifact-manifest.json` 记录发布文件的大小和 SHA256；原始测量数据保持不变。
