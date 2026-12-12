# 服务、性能与 GPU 分析

批次始于 2026-12-12，实测完成于 2026-12-13（Asia/Shanghai）。本轮完成可运行的本地研究服务与一次有负结果的优化实验。默认保留逐请求执行：静态小批处理输出一致，但在实际混合长度回放中没有提速。没有实现或宣称 PagedAttention、连续批处理、生产 SLA 或自动根因确认。

## 固定条件

RTX 3090 24 GiB，Windows WDDM，driver 596.49；PyTorch 2.5.1+cu121、Transformers 4.51.3、FP16 SDPA。驱动显示的 CUDA 13.2 不是本次 PyTorch runtime。模型/数据哈希见同目录清单。性能阶段仅本次模型占用计算资源，保留桌面显示负载；没有停止用户服务或修改驱动。专用 venv 只读复用全局 torch，不称完全隔离环境。

使用开发集预先选出的 Qwen2.5-3B-Instruct 原序基础模型，不加载 LoRA。所有 LLM 配置 greedy、KV cache 开启、最多生成 32 tokens、正常 EOS；三条请求实际均生成 10 tokens。固定训练案例为 llama.cpp#4991、vllm#8321、vllm#4742，按证据 prompt 长度选短/中/长，原序实际长度 205/1169/2008。这是三条实际案例的短时回放，不是全训练分布或真实线上到达分布。

每配置先 3 次预热，并发 1/2/4 各 36 请求，closed-loop、相同顺序；客户端禁用环境代理，仅访问 loopback。Profiler 与正式测量分开。执行顺序为单请求 v1、小批 v1、小批修正 v2、最终代码单请求 v2；不是随机交错多轮实验，不能把小幅波动称显著差异。每个成功轮次 108/108 完成，预热、失败与逐请求原始采样均公开保留。

## 最终代码的 HTTP 结果

延迟为客户端端到端秒数，TTFT 含排队、预处理和网络读取，TPOT 为服务端生成 token 间隔的均值再取请求中位数。

| 配置 | 并发 | 请求/秒 | 延迟 p50 s | 延迟 p95 s | TTFT p95 s | TPOT p50 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 默认单请求 v2 | 1 | 2.625 | 0.378 | 0.554 | 0.327 | 21.38 |
| 默认单请求 v2 | 2 | 2.682 | 0.727 | 0.916 | 0.697 | 21.92 |
| 默认单请求 v2 | 4 | 2.654 | 1.478 | 1.715 | 1.499 | 21.28 |
| 静态小批上限 4 v2 | 1 | 2.385 | 0.429 | 0.617 | 0.387 | 23.31 |
| 静态小批上限 4 v2 | 2 | 2.363 | 0.894 | 1.345 | 1.060 | 27.35 |
| 静态小批上限 4 v2 | 4 | 2.450 | 1.555 | 2.832 | 2.520 | 33.31 |

最终单请求并发 4 的排队 p50/p95 为 1.102/1.199 秒；模型时间 p50 为 0.360 秒，预处理 p50 为 3.18 ms。吞吐约受单 worker 限制，增加并发主要增加排队。峰值 PyTorch allocated 为 6,543,378,944 bytes（约 6.09 GiB），最大逻辑 KV 为 74,354,688 bytes（约 70.91 MiB）；后者是 FP16 GQA 张量公式，不是 allocator 实测。未报告 reserved、长稳运行内存泄漏或真实 OOM 恢复能力。

此前单请求 v1 的并发 1/2/4 吞吐为 2.547/2.538/2.498，p95 为 0.572/0.987/1.779 秒，方向与复测一致。小批 v1 的相应吞吐为 2.450/2.548/2.390，p95 为 0.588/0.990/2.053 秒。所有轮次见 [performance](performance/)，不删除不利结果，不计算不存在的训练成本回本请求量。

TF-IDF 仅分类接口的并发 1/2/4 吞吐为 55.36/113.15/168.38，请求 p95 35.15/37.53/41.22 ms，108 请求零失败。没有生成 token，TTFT/TPOT 为 null；不能将它与 LLM 生成 JSON 的耗时直接称为等价生成算法加速。其质量见 [适配报告](adaptation_report.md)。最初 TF-IDF v1 受本机代理影响，预热返回 502，原始记录保留，修正客户端后另开 v2。

## 小批处理为什么没有保留为默认

实现有界收集、左侧补齐、每行独立 EOS/取消，完成整批后返回最终结果。训练/开发 23 条逐条与批量的解码文本、类别和输出 token 数全部相同，见 [一致性检查](batch-checks/v1/summary.json)；这不是所有输入上的数值等价证明。

v1 在 Windows 上使用 asyncio 5 ms 短等待，实测可提前醒来，并发 4 实际只组成二条批。v2 改为 worker thread 等待，保持事件循环可响应；单请求实际收集等待约 5.7–20.3 ms，不能把配置 5 ms 当精确墙钟。修正后的并发 4 有 28 条请求在四条批、6 条在三条批、2 条单独执行。

v2 并发 4 的补齐 token 总数约为真实 prompt token 总数的 1.76 倍；峰值 allocated 升至 7,303,072,768 bytes（约 6.80 GiB）。模型整批时间 p50 为 1.518 秒，短输入也等待长输入完成；已经结束的行仍在批张量中。这些记录与补齐/整批等待开销一致，但没有逐项消融来分配因果贡献。吞吐未改善且尾延迟恶化，因此默认仍为 `--batch-size 1`，小批仅保留为可复查实验开关。共享批耗时与显存不能按请求相加。

## 真实 CUDA trace

本机 `torch.profiler.supported_activities()` 只有 CPU。PyTorch v2 trace 有 CPU 调度与内存事件，但没有 CUDA kernel lane；算子表的 legacy CUDA event 时间不能冒充 GPU 时间线。[PyTorch profiler 文档](https://docs.pytorch.org/docs/stable/profiler.html) 说明了缺少 CUPTI 时的计时回退。第一次向外置 exFAT 导出因大量小写入停滞，保留中止记录；改为临时盘导出再整文件复制后成功，未把导出耗时计入推理。

随后用已安装 Nsight Systems 2023.2.3 的 `cudaProfilerApi` capture range 取得有效 CUDA trace。一个预热后的真实长请求：输入 2008、输出 10 tokens，共 **16,941 个 CUDA kernels、78 次内存复制**。kernel duration 累计 407.05 ms，其中 GEMM/GEMV 累计 279.29 ms，占 **68.61%**。此为 kernel 时长之和，不是端到端墙钟；被 profile 的 0.505 秒也不作为 benchmark。

通过 CUDA launch correlation 与 NVTX scope 关联：prefill 1 段，1497 kernels，累计 261.59 ms；decode 9 段，15093 kernels，累计 144.80 ms。未落入这两类 forward scope 的 kernel 保留在总数中。NVTX CPU range 时长不等于 GPU 执行时间。完整 kernel/API/NVTX CSV、阶段分析及原始文件哈希见 [Nsight 汇总](profile/nsys-base-raw-v1/)。公开 `analyze_nsys.py` 对本地 SQLite 重算，结果与保存的分析完全一致。

当前记录主要指向矩阵计算和单 worker 排队，KV 容量只占很小部分。没有容量/碎片瓶颈证据，不以自研分页缓存作为本轮业务改进，也没有声称对比或胜过 vLLM/TELLER/Ekka。原始 Nsight/SQLite 含主机环境元数据，仅保留本地；公开安全聚合与哈希，不上传 trace 数据库。

## 服务正确性与交付边界

20 项自动检查覆盖输入校验、目标 loss mask、严格 JSON/unknown 计分、冻结文件与分组篡改检测、引用可见范围、队列/取消/超时/后续恢复及批收集。真实 GPU HTTP 检查验证首 token 后取消、50 ms 超时、16 并发突发的 429 和随后正常请求恢复；最终默认和小批配置均有新记录。小批混合取消结果为一个 cancelled、其余三个 completed。取消是协作式，不能立即抢占当前 prefill kernel。

这仍是 localhost 研究原型。没有独立专家审查、分布外拒答集、真实 CUDA OOM 注入、认证/多租户隔离、长时间压力测试或多卡验证。可复现入口见 [RUNBOOK](../../RUNBOOK.md)；模型质量不稳定的限制由 [模型卡](../../MODEL_CARD.md) 单独说明。最终报告/代码字节由 [artifact_manifest.json](artifact_manifest.json) 登记，原始第三方正文、权重和 adapter 不公开分发。
