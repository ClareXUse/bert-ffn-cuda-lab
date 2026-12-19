# BERT-base 前馈网络 CUDA 优化实验

本项目使用 RTX 3090，研究公开 BERT-base 编码器中前馈网络的推理性能，并用 PyTorch Profiler 分析 GPU 执行情况。

目前已完成 CPU 基线，以及 RTX 4070 Laptop、RTX 3090 的 BERT 推理基线和 CUDA profiling。3090 的小配置分析显示，GEMM 占单层 FFN kernel 累计时间约 90.7%。下一阶段实现并验证融合候选，目前还没有自定义算子的性能结果。

报告入口：[3090 WSL 实验与分析](reports/home-3090-wsl-20261201/REPORT.md)、[3090 Windows 基线](reports/home-3090-windows-20261201/REPORT.md)、[4070 流程验证](reports/4070-local-validation/REPORT.md)、[第一周 CPU 基线](reports/week01-cpu-8945hs-wsl/REPORT.md)。进度见 [当前状态](reports/STATUS.md)。第二轮的[验证方案](reports/round02/PLAN.md)与[4070 流程实测](reports/round02/4070-validation/REPORT.md)分别记录；[3090 正式复测](reports/round02/3090-validation/REPORT.md)已完成 55 个独立子进程、9000 条计时采样、5 组跨精度比较与 5 份 CUDA trace。

12 月 2 日代码复核发现，两条计时路径的正式预热历史不一致，输出检查和 CSV 写入也穿插在采样间。第二轮 Graph/eager 差异保留为探索观察，不能据此量化执行路径的收益。下一步优先修正协议并复测关键配置，见[复核与修正方案](reports/protocol-review-20261202/REVIEW.md)。

本周提交材料：[两页实验报告（PDF）](output/pdf/week01-report.pdf)、[代码与数据说明](reports/week01-delivery/README.md)。

## 实验对象

默认 `google-bert/bert-base-uncased` 预训练权重。标准结构是 12 层、hidden 768、intermediate 3072，激活 **GELU**。单层 FFN 为：Linear → GELU → Linear → 残差 → LayerNorm。eval 模式下 dropout 关闭。

原任务 Bias + ReLU 保留在 `coursework/`。BERT 实验使用模型原有的 GELU 和 LayerNorm，算子实现与替换需保持这一语义。

第二周 Bias + ReLU 已完成实现及[补充复核](reports/week02/audit/README.md)：真实 GPU 114 组输入、memcheck/initcheck 通过，CPU 与 GPU 补充十对进程/形状复测。CPU decode 与 GPU decode 的 host 稳定收益尚未建立，设备时间和批量摊销时间分别报告。开发结果待独立评审验收；[原任务说明](coursework/week02/README.md)及[首次实测](reports/week02/README.md)保留。

导师可从[逐项验收入口](reports/week02/ACCEPTANCE.md)开始，先读[一页实现说明 PDF](output/pdf/week02-implementation.pdf)，再按证据链接核对；完整数据支持无 GPU 的一条命令只读复算。

第三周完成了 Bias+ReLU 图改写和 E4M3FN、置零及组合策略的同输入误差比较。四张图的 12 组可见输出一致，四种形状的误差可离线复算。[第三周报告与复算入口](reports/week03/README.md)

第四周完成CPU共享库、token分片及整体请求效率测评。原版与行列循环版完成三轮配对、六次独立进程运行，1440条正式记录和360条预热全部匹配；四种形状在全部运行中均以串行请求P50最低。行列优化的局部收益尚未转化为各轮稳定的请求收益，退化轮次已保留。[第四周验收入口](reports/week04/ACCEPTANCE.md) · [效率测评与设计](reports/week04/EFFICIENCY.md) · [复现说明](reports/week04/REPRODUCE.md) · [计时修正](reports/week04/PROTOCOL_REVIEW.md) · [历史报告](reports/week04/README.md)

## 环境

RTX 3090 实验使用 Linux 或 Windows + WSL2 Ubuntu。在独立虚拟环境安装 CUDA 版 PyTorch，具体安装命令按官方选择器及实际驱动确定，不修改原有模型环境：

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

运行命令可加 `--require-gpu-name 3090`，避免把其他设备结果当作 3090。环境支持 FP32/FP16，不需要安装视觉或音频包。原课程 CPU CSV 可用 `scripts/summarize_coursework.py base1.csv base2.csv --out summary.csv` 汇总，该脚本单独保留微秒单位并检查每场景 50 个不同 trial。

默认覆盖 batch 1/8、序列长度 32/128/512、单层 FFN/完整编码器，FP32；FP16 用独立目录加 `--dtype float16`。首次需要下载公开权重；支持 `--model /本地模型目录 --local-files-only`。默认禁止远程自定义代码。

`validate_run.py` 按 metadata 声明的采样网格检查每条样本唯一且完整、延迟有限且为正、重复执行误差为零，以及 summary 的分位数和吞吐可复算。开启 profiling 的运行还会重新读取 trace，检查 CPU/CUDA kernel 活动与 metadata 计数一致。该检查验证运行产物，不等于自定义算子正确性验证，也不会自动证明实验环境无干扰。

输出：`raw.csv`（GPU CUDA Event 时间与同步墙钟时间分别保存）、`metadata.json`、可选 Chrome trace 与 profiler 表。完整编码器不含任务 head、分词、H2D 和模型加载；输入是固定种子的合成 token，不能将结果称为业务数据集效果。FFN 输入通过真实模型指定层的前置 hook 捕获，保留该层注意力后的实际激活和残差，非任意随机隐藏张量。

采样在 inference_mode 下进行，warmup 不计入样本。两轮各 50 次，P50/P95 使用最近秩；token/s = batch × sequence / P50 秒。FP32 默认关闭 TF32，FP16 不声称一定使用 Tensor Core。数值稳定性检查、输入捕获、profiling 均在性能采样外。Profiler 会改变运行开销，最终 benchmark 不使用 trace 采样时间。

## 后续实验

CPU 与 BERT 基线已经完成，后续工作如下：

1. 补充其他输入形状的 profiling，检查小配置结论是否适用。
2. 根据 3090 profiling 选择融合点，评估残差 Add+LayerNorm 或 GEMM epilogue；Bias+GELU 可作为基础练习。实现 FP32/FP16 候选，验证边界、精度和非整块输入，接入 PyTorch。
3. 根据 profiling 决定向量化、线程配置等优化；比较 eager、候选实现及 `torch.compile`。Linear 可能已融合 bias，保留原生基线，不人为拆慢。
4. 替换真实 BERT 模块，在相同权重、输入、dtype、attention 实现下，对比算子/FFN/完整编码器的误差和延迟，记录无收益和退化形状。

暂不把 FP8 硬件加速、多卡 NCCL、CUTLASS GEMM 或 TensorRT 插件列为一个月必须完成项。3090 上 FP8 可做数值实验，单卡不构成真实跨卡验证。

## 数据与复现

原始大 trace、权重和环境目录不入 Git。导师需要的经复核小型 CSV、摘要和报告可放 `reports/`，注明源码 commit、模型 revision、GPU、驱动、依赖、命令、计时范围和实验条件。部署和排障记录保存在独立的私有协作仓库。
