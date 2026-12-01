# RTX 3090 Windows 推理基线

2026-12-01

本次在 Windows 11 上完成了 BERT-base 的 FP32、FP16 基线，共 2400 条 GPU 采样，同时复现了原课程的 400 条 CPU 采样。Windows 下能够运行 CUDA 和计时，但当前 PyTorch 构建导出的 profiler trace 缺少 GPU 事件，因此 GPU 瓶颈分析改在 WSL2 中完成，见 [WSL 报告](../home-3090-wsl-20261201/REPORT.md)。本报告保留 Windows 结果，便于分别复现。

## 延迟结果

下表来自未开启 profiler 的 CUDA Event 采样，列出第一轮 50 次的最近秩 P50/P95，单位 ms。两轮原始数据及同步墙钟时间见 [FP32](fp32/) 和 [FP16](fp16/)。

| dtype | scope | B × S | P50 ms | P95 ms |
|---|---|---:|---:|---:|
| fp32 | encoder | 1 × 128 | 4.4769 | 5.3215 |
| fp32 | encoder | 8 × 512 | 75.1657 | 95.2515 |
| fp32 | ffn | 1 × 128 | 0.1096 | 0.1116 |
| fp32 | ffn | 8 × 512 | 2.1903 | 4.7106 |
| fp16 | encoder | 1 × 128 | 3.1130 | 4.1585 |
| fp16 | encoder | 8 × 512 | 26.5430 | 31.7706 |
| fp16 | ffn | 1 × 128 | 0.0543 | 0.0563 |
| fp16 | ffn | 8 × 512 | 0.6900 | 1.2554 |


## 实验条件

固定种子合成 token、全有效 mask、eager attention、eval/inference_mode；FP32 禁用 TF32。FFN 包含真实层的两次 Linear、GELU、残差和 LayerNorm，输入来自实际模型前向。encoder scope 包括 embedding 和 12 层编码器，不含 tokenizer、H2D、pooler 或任务 head。每轮预热 10 次，两个轮次属于同一进程。

下载和安装已结束后开始正式采样；未停止用户桌面应用，显示负载仍在运行。全部配置中，FP32 的最大 P95/P50 约 2.19，FP16 约 2.03，存在尾延迟波动；这些是当前桌面环境基线，不能据此宣称稳定生产吞吐。CUDA Event 区间也可能含 CPU 提交间隙，不是 kernel duration 总和。

Windows 环境为 Python 3.10.9 / PyTorch 2.5.1+cu121 / Transformers 4.44.2。PyTorch 大包下载超时后，通过独立复制既有同版本运行库建立环境，10813 个文件通过 RECORD 哈希验证；未修改原环境、未使用共享包路径或硬链接。见 torch-install-provenance.json 与 requirements-observed.txt。

RTX 4070 Laptop 的实验使用 WSL/Python 3.12/PyTorch 2.7.1+cu126/Transformers 4.57.6，与本次 Windows 环境不同，因此两组结果不用于计算硬件性能比。后续 RTX 3090 WSL 实验已对齐核心依赖，结果另行记录。


## Windows profiling 的限制

B=1、S=128、FP32 的 BERT profiling 返回 `RuntimeError: Profiler trace contains no CUDA kernel events`。实测 supported_activities 也仅包含 CPU。官方 PyTorch 2.5.1 的 [MSVC 构建配置](https://github.com/pytorch/pytorch/blob/v2.5.1/cmake/Dependencies.cmake#L1434-L1439) 关闭了 Kineto CUPTI。

失败运行的 metadata.status 保留为 failed，trace 的大小和 SHA256 见 `profile-native-failed/trace-manifest.json`，完整 trace 留在执行机器。该记录用于排查 Windows 环境，GPU kernel 占比分析使用后来通过检查的 WSL trace。

## 运行与检查记录

- 真实 RTX 3090 24GB；Windows 11/WDDM，驱动 596.49；i9-13900KF。
- 源码 `dde2488a03a4fe4bc5ad9df0f6fd1484ced0edc6`，运行时工作树干净。包含 `9624916` 的计时检查修改。
- 固定预训练 BERT revision `86b5e0934494bd15c9632b12f734a8a67f723594`，权重 SHA256 已核对，见 model-source.json。
- FP32/FP16 各 1200 条 GPU 采样，共 2400 条；每个 dtype 六种形状、两个 scope、两轮各 50 次。另有 10 条 smoke。
- 原课程 CPU 基线两轮共 400 条；MSVC 19.44，`cl /O2 /EHsc /std:c++17 /utf-8` 编译原 bench.cpp。
- 两种 GPU dtype 的重复前向最大绝对误差均为 0；CPU 对参考值误差为 0。GPU 重复稳定性不等于跨精度等价性或候选算子正确性。
- 全部采样覆盖、唯一性、summary 复算通过；两个完整 GPU 运行的跨时钟异常计数均为 0。合并后 15 项单元测试通过。


复现命令见 `commands.txt`；GPU 数据由 `scripts/validate_run.py` 和 `scripts/check_run.py` 检查，CPU 汇总由 `scripts/summarize_coursework.py` 生成。目前完成的是原生基线，自定义 CUDA 算子及其收益仍待验证。

### WSL 安装过程

首次运行时 WSL 3.0.5 已安装，两项 Windows 功能已启用并提示重启，固件虚拟化检查为 true；当时 WSL2 尚不能启动，发行版列表为空，Ubuntu 尚未注册。按用户当时的要求，没有执行重启。

当时记录的继续步骤是 `wsl --install -d Ubuntu --no-launch --web-download`，然后检查 `wsl -l -v` 和 Ubuntu 内的 `nvidia-smi`，按 [环境说明](../../docs/HOME_WINDOWS.md) 创建 Linux 环境并重跑 smoke、profiler 和完整网格。之后用户手动重启，WSL 基线与 CUDA profiling 均已完成，结果另见 WSL 报告。

发布文本使用 LF 换行，测量数值保持不变；原始运行目录留在执行机器。`artifact-manifest.json` 记录发布文件的大小和 SHA256。
