# P06 Windows Agent 工具循环

本入口在 Windows 直接连接本机 Ollama 回环地址。单个 Qwen3 模型通过原生 tool_calls 返回函数名与参数。LangGraph 在模型与工具之间切换，直到得到带来源的答案、发现证据不足或触发停止条件。文档工具运行 M1 的 BM25，避免与生成模型同时装载向量或重排模型。向量、RRF 和重排仍可在 M1 入口独立运行。

模型只能调用 list_runs、get_run_config、compare_runs、summarize_trace、get_evidence、search_docs 和 search_code。工具在独立进程查询只读索引，收到超时会停止该进程。搜索只返回最多三个短摘录。计时比较仍由已有工具从 CSV 复算。每项成功证据分配稳定的任务内编号，最终引用必须使用本次工具返回的编号，由控制器补回 URL。可用 --require-source 多次声明联合题的必需来源类型，缺少的类型会反馈给模型继续查找。数值逐条核对及引用是否支持具体陈述留待 P07。

默认每题最多 8 次工具请求和 300 秒控制器预算。每次工具有 8 秒上限，模型单次默认 100 秒，可对暂时不可用重试一次。模型到达读超时时停止，由日志记录状态。上下文与结果长度均设上限，重复参数不会再执行，连续三次检索没有新增来源也会停止。命令行单任务原先没有驻留模型时会在结束后请求释放。批量检查在一组串行用例内复用模型，组末释放；Ollama 单次保活最多 60 秒。

针对明确指定实验批次的题，--cohort 将实验数据与源码工具限制在该批次。查询其他批次会在工具运行前返回 cohort_mismatch。文档仍可独立按版本检索。

核验模式也能从计时题中识别明确选择的单一登记批次 ID。批次参数与题面冲突时，先提示确认范围。对明确指定形状、预热及 eager/Graph P50 的请求，服务先按该批次查找可比较记录。[批次和分母复核](P33_REQUESTED_COHORT.md)

eager 与 Graph 的 GPU Event 计时比较支持 P50、P95 或同时请求两者。按模式汇总独立进程的同分位数值。相对变化使用对应分位数的 eager 中位数作分母。缺少所请求分位数或计时口径的证据时返还缺证结果。[分位数复核](P34_TIMING_PERCENTILES.md)

登记的同步墙钟采样也支持 P50/P95。两种时钟可以在同一比较请求中指定，各用同口径的进程统计和 eager 分母。同步墙钟覆盖从记录起始 Event 前到结束 Event 同步返回的单次基准调用。[墙钟计时复核](P35_SYNCHRONIZED_WALL.md)

## Windows 复现

使用独立的 Windows CPython 3.10 x64 虚拟环境。依赖锁对应 Windows Python 3.10；试验时使用 3.10.9、LangGraph 1.2.24、Ollama 0.23.0。Ollama 模型标签固定为 qwen3:32b，默认入口会核对实际摘要。可参考 [Ollama Chat API](https://docs.ollama.com/api/chat) 和 [LangGraph Graph API](https://docs.langchain.com/oss/python/langgraph/graph-api)。

```powershell
py -3.10 -m venv .venv
.venv\Scripts\python.exe -m pip install --require-hashes -r agent/runtime-requirements.lock
.venv\Scripts\python.exe -m pip check
.venv\Scripts\python.exe -m unittest discover -s agent/tests
```

运行时需要来自 M1 的语料 SQLite 和证据目录。按 [M1 复现说明](README.md) 建立二轮与 P00 的联合证据根及索引，再调用 index_code。P00 基础报告在未合并的协议分支，同一运行目录里的文件需与清单一致。语料 SQLite 可在 Windows 构建，也可使用已冻结来源构建的 WSL 产物。WSL 只参与索引或依赖准备，真实模型连接由 Windows 进程直接建立。

```powershell
$env:PYTHONUTF8 = '1'
.venv\Scripts\python.exe -m agent.runtime --root tmp/evidence --db tmp/evidence.sqlite --corpus tmp/corpus.sqlite --out tmp/one-question.json --question "请根据 PyTorch 2.7 官方文档解释 CUDA Graph replay 为什么能减少 CPU 开销。"
.venv\Scripts\python.exe -m agent.smoke_runtime --root tmp/evidence --db tmp/evidence.sqlite --corpus tmp/corpus.sqlite --out tmp/p06-new
```

Windows 直接下载轮子在执行端遇到 TLS EOF。本次使用 uv 为 Windows x64/Python 3.10 按哈希解析和暂存轮子，再把目标目录复制到 Windows 独立环境，Windows 内的 pip check 和单元测试均执行通过。

批量结果目录保存每题真实输入、模型摘要和采样配置、原生工具请求、工具结果、引用、token、耗时、停止原因及最终模型驻留状态。工具超时用例将首次文档工具换成会被超时终止的诊断进程，后续使用真实文档工具。模型超时用例对实际 Ollama 请求设置 1 ms 上限，单列故障条件。开发轨迹和独立留出题的边界见 [评测拆分](EVAL_SPLIT.md)。
