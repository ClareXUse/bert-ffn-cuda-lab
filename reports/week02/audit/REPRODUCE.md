# 复核复现

本轮实际测量源码为 `bf306aaf07bdb6b3697b99aaf6d215bb00fb8c11`，与首次 `db34735` 分开。后续统计/归档工具的修订未改变被测运算源码或二进制。当前 checkout 可用构建工具重新编译；构建回执核对每个运算源文件的 Git 提交字节并保存 SHA256，GPU 内嵌 source commit/digest。测试主入口的编译记录见 [correctness receipt](correctness-build-receipt.json)，CPU/GPU 的记录在各结果目录 `build-receipt.json`。

复核环境沿用[原环境记录](../environment.json)，没有安装依赖或修改系统。CPU 使用 VS 2022 x64 Developer Command Prompt，GPU 使用 VS 2019 BuildTools x64 Developer Command Prompt（CUDA 12.2）。以下输出目录必须不存在，避免覆盖旧结果。

```bat
:: VS 2022
python coursework/week02/build_audit.py cpu build/replay/cpu.exe
:: VS 2019 + CUDA 12.2
python coursework/week02/build_audit.py gpu build/replay/gpu.exe
python coursework/week02/build_audit.py correctness build/replay/correctness.exe
build\replay\correctness.exe
compute-sanitizer --tool memcheck --error-exitcode 99 build\replay\correctness.exe
compute-sanitizer --tool initcheck --error-exitcode 99 build\replay\correctness.exe
```

实际构建使用的二进制目录为 `build/audit2`。初次改为绝对输出路径时，NVCC 的 Windows 链接器报 LNK1104，后改用仓库相对路径完成构建；原失败日志留在执行端。没有使用忽略编译器兼容性的开关。

先检查 GPU 进程，随后运行新程序的 smoke。正式三套运行串行执行，不能与 profiler 或其他 GPU 工作并行。

```bat
python coursework/week02/run_gpu.py build/replay/gpu.exe results/week02-replay/smoke --smoke --build-receipt build/replay/gpu.receipt.json
python coursework/week02/audit_run.py run build/replay/cpu.exe build/replay/cpu.receipt.json results/week02-replay/cpu
python coursework/week02/audit_run.py run build/replay/gpu.exe build/replay/gpu.receipt.json results/week02-replay/gpu-isolated
python coursework/week02/audit_run.py run build/replay/gpu.exe build/replay/gpu.receipt.json results/week02-replay/gpu-batch64 --batch-ops 64
```

每套默认十对进程/形状，五对 AB、五对 BA。CPU 50 条采样/进程；GPU 200 条/进程。GPU 预热参数 100 表示 100 次运算，不是 100 批。每个原始 GPU CSV 时间单位 μs；batch64 行中是整批时间，汇总列除以 64 后才是每次摊销时间。两套 GPU 共 32,000 条计时样本、160 个进程、320 次计时外正确性核对；不能将计时样本数当作独立正确性测试数。

归档保持原始文件字节；只读复算无需 GPU、编译器或私有执行目录，Python 标准库即可。

```bat
python coursework/week02/package_audit.py results/week02-replay/cpu
python coursework/week02/package_audit.py results/week02-replay/gpu-isolated
python coursework/week02/package_audit.py results/week02-replay/gpu-batch64
python coursework/week02/package_audit.py reports/week02/audit/cpu --verify
python coursework/week02/audit_run.py summarize reports/week02/audit/cpu --check
python coursework/week02/audit_run.py summarize reports/week02/audit/gpu-isolated --check
python coursework/week02/audit_run.py summarize reports/week02/audit/gpu-batch64 --check
python -m unittest discover -s tests -p test_week02_audit.py -v
python coursework/week02/verify_delivery.py --git-ref HEAD
```

原先的九次运算 Nsight 诊断协议保持不变，用本轮相同哈希的二进制在 ASCII 目录分别输出 `audit-base`、`audit-candidate`。公开的小型统计与核对结果在 `profiler/`；原 `.nsys-rep`、SQLite 的位置由私有协作记录提供，没有上传原 trace。可用 `check_profile.py <绝对SQLite路径> <base|candidate> <输出.json>` 核对；该脚本现在同时检查实际 GPU kernel 数量与名称，Python `-O` 不会禁用必要检查。

`--check` 和总核验命令均只读，不改写提交的结果表。总核验会同时检查哈希、原始文件覆盖、协议约束和每个派生统计单元格。原执行 Python 为 3.10.9；跨 Python 版本只对派生浮点统计允许 `1e-12` 的末位数值容差，原始文件的字节哈希不放宽。重新生成导师 PDF 才需要 reportlab、pypdf、pypdfium2 和中文字体，数据核验不依赖这些包。
