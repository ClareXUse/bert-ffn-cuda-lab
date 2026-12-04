# RTX 3090 Windows Profiler 采集与构建证据

登记的 Windows 采集使用 PyTorch 2.5.1+cu121。该次 FP32 FFN 采集记录了 78 个 CPU 算子事件和 0 个 CUDA kernel 事件，采集状态为失败。Agent 先取回该次运行的元数据和 Trace 清单，再读取 PyTorch v2.5.1 对应提交的构建条件。在启用 Kineto 的 MSVC 构建中，该条件会设置 `LIBKINETO_NOCUPTI=ON`，与记录的现象一致。所安装二进制的具体编译选项仍需从构建产物核实。[原始 Trace 清单](https://github.com/ClareXUse/bert-ffn-cuda-lab/blob/634b98ba93677284c184c7aabc25cd11716f7eb4/reports/home-3090-windows-20261201/profile-native-failed/trace-manifest.json) · [固定提交的构建分支](https://github.com/pytorch/pytorch/blob/a8d6afb511a69687bbb2b7e88a3cf67917e1697e/cmake/Dependencies.cmake#L1548-L1554)

| 复测场景 | 结果 |
| --- | --- |
| 2.5.1 构建来源未启用 | 保留有引用的实测事件数，标记构建依据缺失。 |
| 2.5.1 构建来源已启用 | 中英文诊断均以两次工具查询给出采集与构建证据，模型调用为 0。 |
| 对照三版 `torch.profiler.schedule` | 2.5.1 的函数签名列出 `skip_first` 等五个参数。2.6 和 2.7 的资料还说明了 `skip_first_wait` 如何跳过首轮等待。 |
| 单版 API 查询 | 核验 2.5.1 的活动选择、Trace 导出和形状采集开销。 |

2.5.1 的五段证据取自官方发布提交的 Profiler Python 源码和 CMake 文件，文件与引用片段均按 SHA-256 核验。Windows 和 WSL 的重建对照一致，三条代表请求走通实际 HTTP/SSE。离线重放拒绝四类改动，覆盖 CPU 事件数、构建覆盖状态、构建查询版本和诊断回执缺失。本轮复用历史采集，没有新增 GPU 样本和独立评分。[2.5.1 调度签名](https://github.com/pytorch/pytorch/blob/a8d6afb511a69687bbb2b7e88a3cf67917e1697e/torch/profiler/profiler.py#L409-L418) · [2.6 调度文档](https://docs.pytorch.org/docs/2.6/profiler.html#torch.profiler.schedule) · [Windows 复核](p145-evidence/probe-windows.json) · [WSL 复核](p145-evidence/probe-wsl.json)

首次远程复验在诊断结果比对通过后，到达 12 分钟上限并取消工件上传。后续运行合并文档下载，为发布和跨平台作业预留 18 分钟。[首次远程日志](https://github.com/ClareXUse/bert-ffn-cuda-lab/actions/runs/47239131575/job/144725797467)

```powershell
python -m agent.prepare_demo --docs-via-curl --with-profiler-2-6 --with-profiler-2-5-1 --output tmp/release-data-profiler-diagnosis
python agent/p145-evidence/probe.py --base tmp/release-data --expanded tmp/release-data-profiler-diagnosis --output tmp/capture-diagnosis.json
```
