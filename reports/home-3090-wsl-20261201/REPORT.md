# 家中 RTX 3090：WSL 基线与 CUDA profiling（2026-12-01）

## 结果

GPU profiling 环境阻塞已解除。Ubuntu 26.04.1/WSL2 内能够使用 RTX 3090 24GB，并输出真实 CPU/CUDA trace；Windows 原生基线和失败 trace 保留不动。

- 运行源码：`2d52d5813ce86f6b9782c00c782ef14d2e2cd21e`；metadata 保留 `source_dirty=true`：运行目录存在未跟踪的 models/results 符号链接，分别复用固定权重与输出位置。benchmark 脚本 SHA256 与该 commit 一致，不把该标记改成 false，也不宣称当时工作树干净。
- 模型 revision：`86b5e0934494bd15c9632b12f734a8a67f723594`；预训练 safetensors 的 SHA256 重新校验通过。
- Python 3.12.16，PyTorch 2.7.1+cu126，Transformers 4.57.6；41 项依赖按 4070 冻结清单安装，uv pip check 通过。Ubuntu 和 Python 补丁版本等系统条件仍各自记录，不把环境称为完全相同。
- FP32/FP16 各 1200 条采样：六形状 × FFN/encoder × 两轮各50。重复前向误差均为0，覆盖/唯一性/summary复算通过，跨时钟异常均为0。
- Linux 环境原15项测试通过；新增6项 trace 归属测试，合计21项。
- 小配置 B=1/S=128/FP32：单层 FFN trace 为15个 kernel，encoder trace 为639个 kernel，均有CPU活动。每份 trace 包含3次调用。

## 逐层 FFN 分析

使用 kernel 的 correlation 与 External id 找到 CPU cuda_runtime 启动事件，再按同线程的 bert.layer.N.ffn 范围归属。不能按 GPU 时间戳直接落入 CPU 区间判断异步 kernel，也不累加重叠的 inclusive profiler 父子时间。所有639个 kernel 的启动关联均唯一；12层标记各出现3次。

该 trace 的 kernel duration 总和为 10188.112 µs；12层FFN合计 4105.734 µs，占 **40.30%**。这是 kernel 时长之和的构成，不是端到端墙钟延迟占比；并发 kernel 的时间重叠未作消除。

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

独立单层FFN trace（3次调用）的构成：

| 操作 | kernel合计 µs | 占比 |
|---|---:|---:|
| GEMM | 309.220 | 90.75% |
| GELU | 9.541 | 2.80% |
| LayerNorm | 14.471 | 4.25% |
| Add | 7.523 | 2.21% |

## 未开启 profiler 的延迟

下表为 B=1/S=128 第一轮50次采样的最近秩分位数，单位ms。完整网格及两轮原始数据在 fp32/、fp16/。

| dtype | scope | GPU P50 | GPU P95 | 同步墙钟 P50 |
|---|---|---:|---:|---:|
| fp32 | encoder | 3.2338 | 5.0954 | 3.5518 |
| fp32 | ffn | 0.1083 | 0.1094 | 0.2034 |
| fp16 | encoder | 2.4934 | 4.2455 | 2.7704 |
| fp16 | ffn | 0.0532 | 0.0549 | 0.1367 |

## 实验边界与下一步

采样在下载/安装结束后执行。模型为eval/inference_mode，eager attention，FP32禁用TF32；输入是固定种子合成token和全有效mask。FFN使用实际模型前向激活，包含两次Linear、GELU、残差和LayerNorm。encoder包括embedding和12层编码器，不含pooler、任务head、分词、H2D或模型加载。两个轮次属于同一进程。

每次采样用 CUDA Event 和同步墙钟分别计时；Event 可能含 CPU 提交间隙。Profiler 数据单独采集，不当作 benchmark 延迟。桌面应用仍在运行，P95有波动；当前只是一轮实验网格与一份小配置trace，尚不外推全部形状的GPU瓶颈，也不报告跨硬件加速比。

原生 Linear 已走包含 bias 的 addmm/GEMM 路径。GEMM 占FFN kernel时间约90.7%，因此应保留原生Linear基线，优先评估能保留/改进 GEMM epilogue 的融合方案；另将残差Add+LayerNorm列为独立候选。单独 Bias+GELU 可做语义与边界测试练习，但拆开原生bias融合后再比较会失去真实基线意义。

尚未实现或验收自定义算子；下一阶段需要算子/FFN/完整编码器的输出等价性和性能验证。重复前向误差为0不证明跨精度或候选等价性。

## 复现与证据

run_wsl_validation.sh 保存可移植复现流程，默认写入新目录，原始参数以 metadata 为准；环境和冻结版本已附。单独执行：

```bash
python scripts/analyze_ffn_trace.py results/home-3090-wsl-20261201/profile/encoder-float32-b1-s128.trace.json --out results/home-3090-wsl-20261201/profile/encoder-ffn-attribution.json
```

大trace留在本机 results/home-3090-wsl-20261201/profile/；发布文件名、大小和SHA256见 profile/trace-manifest.json。发布文本统一LF换行，测量数值未更改。artifact-manifest.json校验发布文件字节。
