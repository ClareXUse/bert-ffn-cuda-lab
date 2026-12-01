# 家中 RTX 3090：Windows 原生基线（2026-12-01）

## 完成情况

- 真实 RTX 3090 24GB；Windows 11/WDDM，驱动 596.49；i9-13900KF。
- 源码 `dde2488a03a4fe4bc5ad9df0f6fd1484ced0edc6`，运行时工作树干净。已合入另一端 `9624916` 的计时审计。
- 固定预训练 BERT revision `86b5e0934494bd15c9632b12f734a8a67f723594`，权重 SHA256 已核对，见 model-source.json。
- FP32/FP16 各 1200 条 GPU 采样，共 2400 条；每个 dtype 六种形状、两个 scope、两轮各 50 次。另有 10 条 smoke。
- 原课程 CPU 基线两轮共 400 条；MSVC 19.44，`cl /O2 /EHsc /std:c++17 /utf-8` 编译原 bench.cpp。
- 两种 GPU dtype 的重复前向最大绝对误差均为 0；CPU 对参考值误差为 0。GPU 重复稳定性不等于跨精度等价性或候选算子正确性。
- 全部采样覆盖、唯一性、summary 复算通过；两个完整 GPU 运行的跨时钟异常计数均为 0。合并后 15 项单元测试通过。

## 部分延迟结果

以下为第一轮 50 次的最近秩 P50/P95，单位 ms，均来自未开启 profiler 的 CUDA Event 采样。完整两轮原始数据与同步墙钟时间见各 dtype 目录。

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

## 实验条件与限制

固定种子合成 token、全有效 mask、eager attention、eval/inference_mode；FP32 禁用 TF32。FFN 包含真实层的两次 Linear、GELU、残差和 LayerNorm，输入来自实际模型前向。encoder scope 包括 embedding 和 12 层编码器，不含 tokenizer、H2D、pooler 或任务 head。每轮预热 10 次，两个轮次属于同一进程。

下载和安装已结束后开始正式采样；未停止用户桌面应用，显示负载仍在运行。FP32 最大组 P95/P50 约 2.19，FP16 约 2.03，存在尾延迟波动；这些是当前桌面环境基线，不能据此宣称稳定生产吞吐。CUDA Event 区间也可能含 CPU 提交间隙，不是 kernel duration 总和。

Windows 环境为 Python 3.10.9 / PyTorch 2.5.1+cu121 / Transformers 4.44.2。PyTorch 大包下载超时后，通过独立复制既有同版本运行库建立环境，10813 个文件通过 RECORD 哈希验证；未修改原环境、未使用共享包路径或硬链接。见 torch-install-provenance.json 与 requirements-observed.txt。

另一端 4070 使用 WSL/Python 3.12/PyTorch 2.7.1+cu126/Transformers 4.57.6，因此当前数据不用于计算 3090 对 4070 的硬件性能比。后续 WSL 复测需对齐依赖版本。

## CUDA profiler 尚未通过

真实 BERT B=1/S=128/FP32 的 profiling 尝试被程序拒绝：`RuntimeError: Profiler trace contains no CUDA kernel events`。metadata.status 保留 failed；CPU-only trace 的大小和 SHA256 见 profile-native-failed/trace-manifest.json，原 trace 留在本机。没有 GPU kernel 占比或融合点结论。

官方 PyTorch 2.5.1 的 [MSVC 构建配置](https://github.com/pytorch/pytorch/blob/v2.5.1/cmake/Dependencies.cmake#L1434-L1439) 关闭 Kineto CUPTI；实测 supported_activities 也仅有 CPU。没有放宽 kernel 检查或把 CPU trace 当作 GPU 结果。

## WSL 进度及继续条件

用户已授权安装 WSL2/Ubuntu，明确暂不重启。WSL 3.0.5 已安装，两项 Windows 功能已启用并要求重启。固件虚拟化检查为 true，但当前 WSL2 尚不能启动；发行版列表为空，Ubuntu 尚未注册。安装命令 exit 0 不代表发行版已就绪。

没有执行重启。用户择机重启后，继续 `wsl --install -d Ubuntu --no-launch --web-download`，检查 `wsl -l -v` 与 Ubuntu 内的 nvidia-smi；然后按 docs/HOME_WINDOWS.md 创建与 4070 对齐的 Linux 环境，重跑 smoke、CUDA profiler 和完整网格。

## 复现与验收命令

见 commands.txt；GPU 数据通过 scripts/validate_run.py 和 scripts/check_run.py，CPU 数据通过 scripts/summarize_coursework.py。原始 profiler 失败记录不属于通过验收的 baseline。当前未实现自定义 CUDA kernel，不报告优化加速倍数。

发布文本统一为 LF 换行；测量数值未改动，原始运行目录仍保留本机文件。artifact-manifest.json 校验的是发布版本的字节。
