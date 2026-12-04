# RTX 3090 补充验证

本文保留首次三进程/条件的测量记录。当前更充分的正确性、sanitizer、十对进程复测和 batch64 诊断见[复核报告](audit/README.md)。下列数字不与新协议混算；`max_abs` 为进程前后检查的最大值，未逐条验证计时样本输出。

正式结果与 CPU 实验分开。运行号 `week02-3090-20261204-01`，Windows 11 / WDDM，RTX 3090，驱动 596.49，CUDA Toolkit 12.2.91，CUDA runtime 12020，MSVC 19.29；编译 `-O3 -std=c++17 -arch=sm_86 -Xcompiler /utf-8`。没有更改驱动、系统配置或模型环境。[CUDA 12.2 官方兼容表](https://docs.nvidia.com/cuda/archive/12.2.2/cuda-installation-guide-microsoft-windows/)支持这里使用的 VS 2019 工具链。

先运行八个 smoke 进程，每进程预热 3、采样 5，结果见 [gpu-smoke](gpu-smoke/)。正式实验每条件三进程，每进程预热 100、采样 200，固定随机种子 20261204 打乱 24 个进程顺序，全部串行执行。原始顺序、开始结束时间与源码提交见 [protocol.json](gpu/protocol.json)。没有合并不同进程的采样后当成独立重复；先计算每进程 nearest-rank P50/P95，再取三个进程统计量的中位数。

每个进程使用独立的 non-blocking CUDA stream，在 start/stop Event 之间执行一次运算，base 发射两个 kernel，candidate 发射一个 kernel。Event 间隔包含设备时间轴中的空隙，不能等同于 kernel 时长之和。host wall 从记录 start 前到 stop 同步完成后；`cudaEventElapsedTime` 在 host 计时结束后调用。采样区间内无 malloc/free、H2D/D2H、正确性检查、CSV 输出或 profiler。输出在准备阶段和采样完成后与独立 CPU 参考比较，并检查前后各 128 个哨兵；输入和偏置为非均匀、可精确表示的有限 FP32 值，未覆盖 NaN/Inf 传播语义。

|形状|base 进程 P50 范围 / P95 中位数（μs）|candidate 进程 P50 范围 / P95 中位数（μs）|
|---|---:|---:|
|decode|6.144–6.144 / 6.144|4.096–4.096 / 4.224|
|prefill|7.072–7.168 / 7.168|4.896–4.992 / 5.120|
|long|9.184–9.216 / 9.216|5.888–5.920 / 6.144|
|tail|6.144–6.144 / 6.144|4.096–4.096 / 4.192|

|形状|host base 进程 P50 范围 / P95 中位数（μs）|host candidate 进程 P50 范围 / P95 中位数（μs）|
|---|---:|---:|
|decode|25.7–26.2 / 30.3|23.2–26.1 / 27.1|
|prefill|26.2–32.7 / 36.0|24.1–24.3 / 26.1|
|long|32.7–38.6 / 37.1|24.9–25.4 / 39.8|
|tail|25.5–25.7 / 43.0|23.2–26.1 / 32.5|

完整[逐进程结果](gpu/process-summary.csv)保留了 prefill candidate p1 的 host P95=186.8 μs、tail base p0 的 host P95=210.9 μs；中位数表不会显示所有长尾，不能据此声称稳定的应用延迟改善。进程启动前的设备状态保存为每进程 `.device.csv`。运行前没有发现模型计算进程；Windows 显示/桌面应用未停止，因此不是 GPU 完全隔离实验。

Nsight Systems 2023.2.3 独立测 tail，每路径一次准备、三次预热、五次采样，共九次运算。原始统计见 [base kernel](profiler/base_cuda_gpu_kern_sum.csv)、[candidate kernel](profiler/candidate_cuda_gpu_kern_sum.csv)及同目录 API 表。base 各有 9 次 Add 和 ReLU，candidate 有 9 次 BiasReLU；base/candidate 的 cudaMalloc 分别为 4/3 次。`check_profile.py` 从 SQLite 检查 10 次 EventRecord、5 次 memcpy 和 18/9 次 kernel 发射，并确认分配早于第一个 Event、拷贝不在采样跨度内。诊断时长不用于正式加速比。

最初 Nsight 对中文路径报 executable not found / character conversion failed。将相同 SHA256 的可执行文件复制至 ASCII 路径后成功，无须改系统。失败日志与 `.nsys-rep`/SQLite 保留在执行端，私有协作仓库记录绝对位置；公开[trace 清单](profiler/trace-manifest.json)只列文件名、大小与 SHA256。

GPU 活跃用户缓冲量（含两端哨兵）分别为 base `4*(3N+h+256)`、candidate `4*(2N+h+256)` 字节，差为 `4N`。这来自实际分配代码与调用次数；CUDA context、驱动、allocator 开销和宿主验证数组没有计入，也没有测量整个进程实际峰值显存。
