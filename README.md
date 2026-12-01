# BERT-base 前馈网络 CUDA 优化实验

导师确认的范围：公开 BERT-base、编码器前馈网络推理性能、真实 PyTorch Profiler 分析；GPU 使用个人 RTX 3090。

当前交付为 **基线与 profiling 工程及本机实测报告**。本机 4070 Laptop 的 FP32/FP16 基线和 CUDA profiler 已运行，家中 3090 尚待复测。自定义 CUDA kernel、模型替换和优化收益尚未实现或验证。

已完成报告：[原课程第一周 CPU 基线](reports/week01-cpu-8945hs-wsl/REPORT.md)、[BERT 4070 本机验证](reports/4070-local-validation/REPORT.md)。

## 实验对象

默认 `google-bert/bert-base-uncased` 预训练权重。标准结构是 12 层、hidden 768、intermediate 3072，激活 **GELU**。单层 FFN 为：Linear → GELU → Linear → 残差 → LayerNorm。eval 模式下 dropout 关闭。

原任务 Bias + ReLU 保留在 `coursework/`，供前两周基础任务使用。BERT 路线逐步扩展为 Bias + GELU，不能把 ReLU 替换进预训练 BERT，也不将 RMSNorm 作为本项目的主算子。

## 环境

推荐家中机器使用现有 Linux 或 Windows + WSL2 Ubuntu。在独立虚拟环境安装 CUDA 版 PyTorch，具体安装命令按官方选择器及实际驱动确定，不修改原有模型环境：

- https://pytorch.org/get-started/locally/
- https://docs.nvidia.com/cuda/wsl-user-guide/index.html

```bash
python -m venv .venv
# Linux/WSL: source .venv/bin/activate
# PowerShell: .venv\Scripts\Activate.ps1
# First install CUDA-enabled torch using the official selector.
python -m pip install -r requirements.txt
python scripts/environment.py --out results/environment.json
```

GPU kernel 编译阶段还需要匹配的 CUDA Toolkit/nvcc 和 C++ 编译器，单纯安装 PyTorch 不代表已有 nvcc。WSL 使用 Windows 主机 GPU 驱动，不在 WSL 内另装 Linux 显示驱动。

## 首次运行

```bash
python scripts/benchmark.py --batches 1 --lengths 32 --warmup 5 --samples 10 --rounds 1 --scopes ffn --out results/smoke
python scripts/benchmark.py --out results/baseline-01
python scripts/summarize.py results/baseline-01/raw.csv --out results/baseline-01/summary.csv
python scripts/validate_run.py results/baseline-01
python scripts/check_run.py results/baseline-01
python scripts/benchmark.py --batches 1 --lengths 128 --samples 10 --rounds 1 --profile --out results/profile-01
```

家中验收命令可加 `--require-gpu-name 3090`，避免把其他设备结果当作 3090。环境支持 FP32/FP16，不需要安装视觉或音频包。原课程 CPU CSV 可用 `scripts/summarize_coursework.py base1.csv base2.csv --out summary.csv` 汇总，该脚本单独保留微秒单位并检查每场景 50 个不同 trial。

默认覆盖 batch 1/8、序列长度 32/128/512、单层 FFN/完整编码器，FP32；FP16 用独立目录加 `--dtype float16`。首次需要下载公开权重；支持 `--model /本地模型目录 --local-files-only`。默认禁止远程自定义代码。

`validate_run.py` 按 metadata 声明的采样网格检查每条样本唯一且完整、延迟有限且为正、重复执行误差为零，以及 summary 的分位数和吞吐可复算。开启 profiling 的运行还会重新读取 trace，检查 CPU/CUDA kernel 活动与 metadata 计数一致。该检查验证运行产物，不等于自定义算子正确性验证，也不会自动证明实验环境无干扰。

输出：`raw.csv`（GPU CUDA Event 时间与同步墙钟时间分别保存）、`metadata.json`、可选 Chrome trace 与 profiler 表。完整编码器不含任务 head、分词、H2D 和模型加载；输入是固定种子的合成 token，不能将结果称为业务数据集效果。FFN 输入通过真实模型指定层的前置 hook 捕获，保留该层注意力后的实际激活和残差，非任意随机隐藏张量。

采样在 inference_mode 下进行，warmup 不计入样本。两轮各 50 次，P50/P95 使用最近秩；token/s = batch × sequence / P50 秒。FP32 默认关闭 TF32，FP16 不声称一定使用 Tensor Core。数值稳定性检查、输入捕获、profiling 均在性能采样外。Profiler 会改变运行开销，最终 benchmark 不使用 trace 采样时间。

## 优化路线与验收

1. 复现原课程 CPU 基线，同时建立 3090 上真实 BERT 基线，解释 FFN 占比。
2. 实现 FP32/FP16 Bias + GELU CUDA 算子，验证边界、精度和非整块输入，接入 PyTorch。
3. 根据 profiling 决定向量化、线程配置等优化；比较 eager、候选实现及 `torch.compile`。Linear 可能已融合 bias，保留原生基线，不人为拆慢。
4. 替换真实 BERT 模块，在相同权重、输入、dtype、attention 实现下，对比算子/FFN/完整编码器的误差和延迟，记录无收益和退化形状。

暂不把 FP8 硬件加速、多卡 NCCL、CUTLASS GEMM 或 TensorRT 插件列为一个月必须完成项。3090 上 FP8 可做数值实验，单卡不构成真实跨卡验证。

## 结果与提交

原始大 trace、权重和环境目录不入 Git。导师需要的经复核小型 CSV、摘要和报告可放 `reports/`，注明源码 commit、模型 revision、GPU、驱动、依赖、命令、计时范围和实验条件。此仓库只放交付内容，不放远程机器凭据与私人 CV/合同。
