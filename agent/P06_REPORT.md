# P06 真实模型工具循环交付

RTX 3090 开发端在 Windows 用本地 Qwen3 32B Q4_K_M 和 Ollama 0.23.0 执行了十种开发场景。模型通过原生 tool_calls 选择函数和参数，工具在 Windows 子进程上访问本地只读证据。LangGraph 管理多轮调用、来源覆盖提示、证据不足和预算终止。17 项单元测试通过，模型运行和测试替身的结果分别保存。未追加 BERT GPU 跑分。

| 场景 | 实际观察 | 轨迹 |
|---|---|---|
| 纯文档 | 只调用 search_docs，引用 PyTorch 2.7 CUDA Graphs 的机制章节 | [文档](p06-traces/p06-live-04/docs.json) |
| 纯数据 | 调用 list_runs 和 compare_runs，从 CSV 复算 P00 约 2.720／1.310 ms，分母为 eager，变化 −51.84% | [数据](p06-traces/p06-live-04/data.json) |
| 旧协议联合题 | 真实查到原始 CSV、旧探针和 PyTorch 2.7 文档。eager／Graph 约 2.573／1.160 ms；依据固定行号指出额外 replay 预热和采样间操作，将差异限定为探索性观察 | [三路证据](p06-traces/p06-live-06/legacy_joint.json) |
| P00 新协议 | 读取两种模式的元数据并定位 measure，核对各 100 次正式预热、Graph 额外捕获和采样外的检查、写入 | [新协议](p06-traces/p06-live-06/controlled.json) |
| 错误版本 | 2.5 查询返回 source_version_missing，以证据不足结束 | [版本](p06-traces/p06-live-04/wrong_version.json) |
| 缺失证据 | 指定 ID 未登记，未给出长尾因果判断 | [缺失](p06-traces/p06-live-04/missing_evidence.json) |
| 非法参数 | compare_runs 首次使用 us 被拒，模型改为 ms 并取得真实结果 | [参数](p06-traces/p06-live-04/invalid_argument.json) |
| 工具超时 | 首次文档子进程被故障注入拖延并终止，模型改写查询，随后取得实际文档 | [工具超时](p06-traces/p06-live-04/tool_timeout.json) |
| 重复请求 | 首次证据查询返回未知 ID，相同参数第二次未执行子进程，控制器以 no_new_evidence 停止 | [重复](p06-traces/p06-live-04/duplicate.json) |
| 模型超时 | 实际 Ollama 请求使用 1 ms 诊断上限，控制器记录 model_timeout，未调用工具 | [模型超时与释放](p06-traces/p06-live-05/model_timeout.json) |

还通过真实 Windows 工具子进程验证了 summarize_trace 与已登记的 get_evidence。RTX 3090 二轮的 FP16 编码器 profile 返回 675 个 kernel，并明确只提供已核查的摘要。

## 修正过程和限制

联合题的首版只查实验数据。增加所需来源类型后，模型查到了三类来源，却把 P00 数值用于旧实验。随后加入可声明的实验批次范围，工具运行前会校验批次。新版 P00 题最初出现 JSON 截断，随后出现错误的阶段解读，因此调整了输出预算及检索条件，并把两种模式的检查记录直接返回给模型。所有失败轨迹均保留。最终定向复测明确给了要核对的源码函数和官方章节。模型仍可能附上不支持具体陈述的额外引用。例如旧协议联合题同时引用了相关的 Why CUDA Graphs 和无关的 DDP 小节。P06 当前校验来源身份、范围和引用编号，逐条语义支持与数字核对留 P07。

模型上下文为 8192，最终版本输出预算为 640 token，temperature 为 0，seed 为 2026，关闭思考输出。完整执行组开始时模型未驻留，首次模型响应约 7.46 秒，其中服务报告的加载约 4.93 秒。组内已驻留的响应单独记录，典型服务加载约 0.05 秒。日志中的 token 是各次模型响应上报的计数之和。早期释放请求返回 unload 后立即读取仍看到驻留。后续增加有限轮询，定向实测确认模型卸载。推理的短时诊断与原 BERT 采样分开。

## 复核入口

执行命令和 Windows 环境见 [运行说明](RUNTIME.md)。[轨迹清单](p06-traces/artifact-manifest.json)记录输入索引、依赖和发布文件的哈希。发布轨迹保留实际工具参数、结果和引用。官方第三方摘录保留长度与哈希，完整摘录保留在执行端。对最终引用逐项验证了 Git 源文件或源码行哈希、官方页面与小节，以及任务内引用编号映射。批次、耗时、token 与停止原因由原始日志复算。

这里是开发轨迹，独立留出集、持久化恢复、HTTP/MCP 服务与部署继续按后续 M2/M3 任务验收。P06 PR 以未合并的 M1 分支为基底，便于只看本次改动。
