# CPU 基础任务：Bias + ReLU

本部分对应最初布置的 CPU 基线任务。复现导师提供的分步实现，完成四种形状、两轮各 50 次计时，检查正确性并汇总 P50、P95 和吞吐。结果表见 [日报第一节](REPORT.md)，可直接下载 [CPU 代码与数据包](cpu-code-and-data.zip)。

## 代码

- [bench.cpp](../../coursework/工具/bench.cpp)：计时入口；base 分支为先 Add、再 ReLU 的两次遍历，正确性检查在计时外。
- [lab.py](../../coursework/工具/lab.py)：按形状表调用程序，保存逐次采样。
- [candidate.hpp](../../coursework/工具/candidate.hpp)、[element.cuh](../../coursework/工具/element.cuh)：编译依赖。candidate 为原工具中的 CPU 模拟路径，本次仅测 base，不能当作 GPU 实现或融合收益。
- [形状.csv](../../coursework/输入/形状.csv)：四组 T/H。
- [summarize_coursework.py](../../scripts/summarize_coursework.py)：覆盖、误差检查及汇总；依赖 [summarize.py](../../scripts/summarize.py) 中的分位数函数。

以上 C++ 和驱动代码来自任务提供的工具；本次工作为基线复现、统计和分析。

## 数据

运行环境为 AMD Ryzen 9 8945HS、Ubuntu/WSL2、GCC 13.3.0。每种形状预热 10 次、采样 50 次，两轮共 400 条；误差均为 0。原始数据未改动：

- [第一轮 base1.csv](../../reports/week01-cpu-8945hs-wsl/base1.csv)
- [第二轮 base2.csv](../../reports/week01-cpu-8945hs-wsl/base2.csv)
- [summary.csv](../../reports/week01-cpu-8945hs-wsl/summary.csv)：轮次 round=0/1，对应报告第一轮、第二轮。
- [原 CPU 实验记录](../../reports/week01-cpu-8945hs-wsl/REPORT.md)

P50、P95 使用最近秩分位数，计时单位 µs，吞吐为 token/s。两轮分别统计，不把不同设备或不同轮次混在一起。long 的两轮 P50 相差约 8.15%；未锁频，未隔离桌面后台负载，不能据此判断优化收益。

## 复算与复现

解压 CPU 附件后，从解压目录执行。只核对已有结果无需编译：

```bash
python scripts/summarize_coursework.py data/base1.csv data/base2.csv --out summary-recomputed.csv
python -m unittest discover -s tests -v
```

需要重新采样时，使用 Linux/WSL 和 GCC，并写入新目录：

```bash
mkdir -p results/new-cpu-run
g++ -O2 -std=c++17 coursework/工具/bench.cpp -o results/new-cpu-run/bench
python coursework/工具/lab.py bench results/new-cpu-run/bench base results/new-cpu-run/base1.csv
python coursework/工具/lab.py bench results/new-cpu-run/bench base results/new-cpu-run/base2.csv
python scripts/summarize_coursework.py results/new-cpu-run/base1.csv results/new-cpu-run/base2.csv --out results/new-cpu-run/summary.csv
```

这是 CPU 分步基线，不含新写的 CUDA kernel。BERT GPU 代码另见 [GPU 实验入口](GPU.md)。
