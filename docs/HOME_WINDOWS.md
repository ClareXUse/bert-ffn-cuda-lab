# 家中 RTX 3090：Windows 基线与 WSL profiling

Windows 原生 CUDA Event 基线与 WSL/Linux 基线应分开记录，不能合并成同一实验。桌面显示负载、WDDM 调度、CPU 提交间隙都会进入当前计时口径。

## 已定位的 profiler 限制

PyTorch 2.5.1 官方 [Dependencies.cmake](https://github.com/pytorch/pytorch/blob/v2.5.1/cmake/Dependencies.cmake#L1434-L1439) 在 MSVC 构建时设置 `LIBKINETO_NOCUPTI=ON`。本机短矩阵乘法探针成功执行 CUDA，但导出的 Chrome trace 只有 CPU 事件，CUDA kernel 数为 0。

因此不能用 CUDA 可用、CUDA Event 非零或 profiler 表中的时间替代 CUDA trace 验收。`benchmark.py --profile` 的 kernel 检查必须保留；失败目录与 metadata 也必须保留。Windows 上仍可先完成真实预训练 BERT 的非 profiler 基线。

## Windows 复现

独立 `.venv`；不使用 `--system-site-packages`，不修改 Anaconda、QwenStudio 或 ComfyUI 的包。当前实验选择 Python 3.10、PyTorch 2.5.1+cu121、Transformers 4.44.2、safetensors 0.4.5、NumPy 1.26.4；完整依赖以报告中的冻结文件为准。

官方 torch wheel：`torch-2.5.1+cu121-cp310-cp310-win_amd64.whl`；SHA256：`9b22d6d98aa56f9317902dec0e066814a6edba1aada90110ceea2bb0678df22f`。安装方式见 [PyTorch 官方历史版本](https://pytorch.org/get-started/previous-versions/#v251)。

本次 Windows 大包下载超时，改为将已有同版本安装的文件独立复制到 `.venv`，逐文件验证 `RECORD` 的 SHA256，不使用硬链接或共享包路径。安装来源与校验数量记录在 `torch-install-provenance.json`；不声称已完成官方 wheel 整包哈希校验。

模型：`google-bert/bert-base-uncased`，revision `86b5e0934494bd15c9632b12f734a8a67f723594`。`model.safetensors` SHA256：`68d45e234eb4a928074dfd868cead0219ab85354cc53d20e772753c6bb9169d3`。本地模型目录保留 `SOURCE.json`，确保 metadata 可以恢复模型来源和 revision。

```powershell
.\.venv\Scripts\python.exe scripts/environment.py --out results/environment.json
.\.venv\Scripts\python.exe scripts/benchmark.py --model models/bert-base-uncased --local-files-only --require-gpu-name 3090 --batches 1 --lengths 32 --warmup 5 --samples 10 --rounds 1 --scopes ffn --out results/home-smoke
.\.venv\Scripts\python.exe scripts/benchmark.py --model models/bert-base-uncased --local-files-only --require-gpu-name 3090 --out results/home-fp32
.\.venv\Scripts\python.exe scripts/summarize.py results/home-fp32/raw.csv --out results/home-fp32/summary.csv
.\.venv\Scripts\python.exe scripts/validate_run.py results/home-fp32
```

FP16 使用独立目录并加 `--dtype float16`。输出目录不为空时必须另取 run_id，不覆盖先前证据。

## WSL 后续验收

2026-12-01 更新：用户已手动重启；Ubuntu 26.04.1 与独立 Linux 环境已就绪，3090 真实 CUDA profiling 和 Linux 完整基线均通过。结果见 [WSL 报告](../reports/home-3090-wsl-20261201/REPORT.md)。下文保留此前安装与继续条件的记录。

用户已授权安装 WSL2/Ubuntu，但未授权重启。安装所需组件可以启用并等待重启；不得把“已下载包”或“组件已启用”写成“Ubuntu 已能启动”。[微软 WSL 安装说明](https://learn.microsoft.com/en-us/windows/wsl/install)。

待系统具备启动条件后：

1. 检查 `wsl --status` 和 `wsl -l -v`，确认 Ubuntu 使用 WSL2；在 Ubuntu 中验证 `nvidia-smi`，不另装 Linux 显示驱动。
2. 在 Linux 文件系统创建单独 Python 环境；与已回报的 4070 环境对齐 Python 3.12、PyTorch 2.7.1+cu126、Transformers 4.57.6，并参考其依赖冻结文件。保留新的环境报告。Windows 2.5.1 结果只作为单独的平台基线，不用于推导两张卡的性能比。
3. 复用上述固定权重与源码版本，先运行 smoke，再运行小配置 `--profile --require-gpu-name 3090`。
4. 核对 trace 中真实 CUDA kernel 事件、12 层 FFN 标记和 CPU 活动，之后再跑 Linux FP32/FP16 完整网格。
5. 所有 profiling 分析仅使用通过 kernel 活动检查的 trace；不把 Windows CPU-only trace 的算子占比当作 GPU 瓶颈结论。
