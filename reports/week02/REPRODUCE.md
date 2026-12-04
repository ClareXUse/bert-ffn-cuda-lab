# 复现记录

本文记录首次运行的固定提交与命令；需要检出下述 `db34735` 提交才能原样执行旧入口。当前代码增加了构建回执要求，新的构建、运行及无 GPU 复算命令见[复核复现](audit/REPRODUCE.md)。首次原始数据没有被新一轮结果覆盖。

运行号 `week02-3090-20261204-01`。任务起点 `77a97af924a6670bf6b9a4af38f3ef7977a1439b`，实测源码 `db3473564c8786cd9cad55c1ed8f29e680542d07`，分支 `home/week02-fused-bias-relu`。CPU 测量发生在该源码提交前，所用源码字节与该提交一致；GPU smoke/正式测量在提交后。报告与后续 profiler 核对脚本不改变实测源码。未合并任何 Agent 开发分支。

使用 Windows 11 专业版 10.0.26300、i9-13900KF、RTX 3090；详细环境与二进制 SHA256 见 [environment.json](environment.json)。CPU 原始 CSV 各 200 行，共 400 条；GPU 正式 CSV 共 4,800 条，smoke 40 条，互不混合。CSV 与文档的大小、SHA256 见 [artifact-manifest.json](artifact-manifest.json)。基线首次失败见 [initial/index-test.log](initial/index-test.log)，原始测试源码在起点提交中。

以下命令在仓库根目录、相应 x64 Developer Command Prompt 中执行。CPU 使用 VS 2022 工具链 14.44，GPU 使用 VS 2019 BuildTools 14.29，CUDA 12.2。重新测量请使用新输出目录，避免覆盖已提交的原始记录。无需 PyTorch、模型或 Python 第三方包。

```bat
mkdir build
cl /nologo /O2 /EHsc /std:c++17 /utf-8 coursework\工具\index_test.cpp /Fe:build\index_test.exe /Fo:build\index_test.obj
cl /nologo /O2 /EHsc /std:c++17 /utf-8 coursework\week02\semantic_test.cpp /Fe:build\semantic_test.exe /Fo:build\semantic_test.obj
cl /nologo /O2 /EHsc /std:c++17 /utf-8 coursework\工具\bench.cpp /Fe:build\bench.exe /Fo:build\bench.obj
build\index_test.exe
build\semantic_test.exe
mkdir results\week02-replay\cpu
python coursework\工具\lab.py bench build\bench.exe base results\week02-replay\cpu\base.csv
python coursework\工具\lab.py bench build\bench.exe candidate results\week02-replay\cpu\candidate.csv
python scripts\summarize_coursework.py results\week02-replay\cpu\base.csv results\week02-replay\cpu\candidate.csv --out results\week02-replay\cpu\summary.csv
```

切到 VS 2019 x64 Developer Command Prompt 后编译 GPU；先检查 `nvidia-smi`，不要与模型或其他 GPU 任务并发，不停止其他用户进程。

```bat
nvcc -O3 -std=c++17 -arch=sm_86 -Xcompiler /utf-8 coursework\week02\gpu_bench.cu -o build\gpu_bench.exe
python coursework\week02\run_gpu.py build\gpu_bench.exe results\week02-replay\gpu-smoke --smoke
python coursework\week02\summarize_gpu.py results\week02-replay\gpu-smoke
python coursework\week02\run_gpu.py build\gpu_bench.exe results\week02-replay\gpu
python coursework\week02\summarize_gpu.py results\week02-replay\gpu
```

独立 Nsight 诊断使用相同 GPU 二进制，复制到 ASCII 工作目录后逐条运行；两份报告使用不同输出名。原执行命令如下，`nsys` 取已安装的 2023.2.3 版本，基准路径按机器调整。

```bat
nsys profile --trace=cuda --sample=none --cpuctxsw=none --output=base gpu_bench.exe base 7 769 3 5
nsys profile --trace=cuda --sample=none --cpuctxsw=none --output=candidate gpu_bench.exe candidate 7 769 3 5
nsys stats --report cuda_gpu_kern_sum,cuda_api_sum --format csv --output . base.nsys-rep
nsys stats --report cuda_gpu_kern_sum,cuda_api_sum --format csv --output . candidate.nsys-rep
```

导出的 SQLite 用 `python coursework/week02/check_profile.py <绝对路径.sqlite> base <输出.json>` 核对，candidate 同理。公开 profiler CSV 为原工具导出；trace 原件、失败日志及机器路径保存在执行端，位置在私有 Issue #17 回报中。未测整个进程内存峰值，未做应用集成、跨设备或持续负载实验；正式统计不使用 profiler 运行的耗时。
