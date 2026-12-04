# 留出命题的官方文档来源

把六条 PyTorch 2.7 官方文档事实登记为可核验的取证目标。公开开发题仍为 120 道。已登记事实从四条增至十条，其中六条来自开发题未使用的小节，可供审查端独立命题。

| 主题 | 可核对范围 |
| --- | --- |
| 计时块大小 | `blocked_autorange` 用试运行选择每个计时块的执行次数，以分摊计时和同步开销。[PyTorch Benchmark](https://docs.pytorch.org/docs/2.7/benchmark_utils.html#torch.utils.benchmark.Timer.blocked_autorange) |
| 测量波动 | `adaptive_autorange` 的参数说明与实现使用四分位距除以中位数。登记引用采用该参数说明，避开同页采用均值的伪代码。[参数说明](https://docs.pytorch.org/docs/2.7/benchmark_utils.html#torch.utils.benchmark.Timer.adaptive_autorange) · [定版实现](https://github.com/pytorch/pytorch/blob/v2.7.0/torch/utils/benchmark/utils/timer.py#L403-L412) · [置信度实现](https://github.com/pytorch/pytorch/blob/v2.7.0/torch/utils/benchmark/utils/common.py#L169-L170) |
| GPU 计时 | CUDA Event 示例在前后记录启用计时的事件，完成同步后读取区间毫秒数。[CUDA 异步执行](https://docs.pytorch.org/docs/2.7/notes/cuda.html#asynchronous-execution) |
| 跨流使用 | `wait_stream` 控制执行顺序，`record_stream` 保留张量在另一条流上的使用记录。[CUDA streams](https://docs.pytorch.org/docs/2.7/notes/cuda.html#cuda-streams) |
| Profiler 周期 | `schedule` 区分等待、预热、采集，以及首次跳过等待的配置。[Profiler schedule](https://docs.pytorch.org/docs/2.7/profiler.html#torch.profiler.schedule) |
| GEMM 累加精度 | 为 FP16 与 BF16 分别控制部分 CUDA GEMM 的低精度规约。[Numerical accuracy](https://docs.pytorch.org/docs/2.7/notes/numerical_accuracy.html#reduced-precision-reduction-for-fp16-and-bf16-gemms) |

冻结检查以官方小节锚点连接同一小节的不同段落。开发题和留出题通过引用目标、检索目标或事实标签使用同一已登记小节时，都会触发检查。同页的不同小节仍可分别使用。重建索引时核对 10 个锚点、25 个段落 ID 和 12 个事实证明段落。

Windows 与 Linux 复核了 10 条文档事实的冻结结果、新增六条的检索回执和引用校验。片段改动或缺少请求版本时均返回失败。本次复核使用工具回执，正式留出命题和人工盲评另行验收。[复核回执](p77-evidence/windows-document-inventory.json)
