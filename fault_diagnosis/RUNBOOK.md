# 本地首轮实验

第二轮使用 [独立迭代协议](ITERATION_2_PROTOCOL.md)，保留下文的首轮复现命令。新划分时增加 `freeze_dataset --previous <上一轮冻结目录>`：旧 test/cross_engine 的整个关联组进入隔离清单，旧 train/dev 只能留在开发侧。旧冻结文件也会核对哈希。新报告见 [第二轮结果](reports/2026-12-13-iteration2/report.md)。

第二轮训练支持 `--epochs 1|3 --seed 42`，固定四个学习率/轮数组合；额外 seed 43 仅检查开发稳定性。短标签对照入口是 `python -m fault_diagnosis.short_label --data <data> --model <model> --out <new-output> [--mode raw|evidence] [--retrieval]`。检索索引只含 train 正文；三个候选标签 logits 不是校准置信度，序列化成功率不能当作自由生成 JSON 的成功率。

适配器服务优化先运行 `python -m fault_diagnosis.check_merge --data <data> --model <model> --adapter <adapter> --out <new-checks>`。只有训练/开发逐条贪心输出一致后才给 `serving` 增加 `--merge-adapter`；FP16 合并有舍入差异，有限案例一致不证明任意输入数值等价。`nsys_capture` 同时支持 `--adapter` 与 `--merge-adapter`，保证 profiling 配置与实际服务一致。原始测试集不能用来调合并容差。

选型后补充同证据输入的未微调消融，沿用第一轮固定提示，不改变已锁定的选型；登记文件明确该对照不是事前选型候选。旧5条探索性拒答检查也未用于调参；[后续复查](reports/2026-12-13-triage/legacy_reassessment.json)指出至少一条参考未确认，不能作为可靠拒答错误率，原始输出和隔离保持不变。

协议见 [EXPERIMENT_PROTOCOL.md](EXPERIMENT_PROTOCOL.md)。这是两类候选原因的小样本研究流程，输出引用可核对，但不声称已经证实根因或学会生成修复方案。原始正文、讨论、逐条复核、模型和 adapter 均放仓库外。

## 环境与模型

Python 3.10，PyTorch 2.5.1+cu121，RTX 3090。安装 `requirements-model.txt`；该文件不替用户决定 CUDA wheel。实际本机环境只读复用已有 PyTorch，其余依赖在专用 venv 内安装；不是完全独立环境。全局 Jupyter/conda 工具的依赖冲突不属于本实验运行入口，仍应保存 `pip freeze` 和导入核验记录。

模型固定 `Qwen/Qwen2.5-3B-Instruct@aa8e72537993ba99e69dfaafa59ed015b17504d1`。从固定修订下载完整 tokenizer/config/safetensors，核对发布方 LFS SHA256；运行设置 `local_files_only=True`、`trust_remote_code=False`。此 3B 模型为 Qwen Research License，不是 Apache-2.0，本项目不再分发权重或 adapter。

## 数据门槛

`history.py` 记录 GitHub 正文编辑历史，编辑过但未恢复初版的文本不进入训练。`collect_pool.py` 保留原始响应、失败和完整评论分页。`source_rights.py` 记录候选时间段起点及每次 LICENSE 改动；脚本识别不是法律审查或自动许可批准。

对每条入选记录完整读取原始正文和全部取得的讨论，人工/助手显式填写复核决定、原文支持及问题家族。近重复复核文件必须对应同一复核版本；在全候选池关联图上合并共同 issue、修复、提交和人工家族。之后 `freeze_dataset.py` 校验原始哈希、初始正文、引用与复用记录，生成只读数据和划分 manifest。助手复核不等于独立专家验收。

```powershell
python -m fault_diagnosis.freeze_dataset --snapshots <快照目录> --history <历史目录> --reviews <复核.json> --rights <已核验许可.json> --dedup-review <近重复复核.json> --holdout nvidia/tensorrt-llm --out <新的冻结目录>
```

## 训练和质量对照

每次输出必须使用新目录，保留失败记录。以下 `<data>` 为冻结目录，`<model>` 为本地固定模型目录。

```powershell
python -m fault_diagnosis.experiment evaluate --data <data> --model <model> --method rules --splits dev --out <rules-dev>
python -m fault_diagnosis.experiment evaluate --data <data> --model <model> --method tfidf --splits dev --out <tfidf-dev>
python -m fault_diagnosis.experiment evaluate --data <data> --model <model> --method llm --input-mode raw --splits dev --out <base-raw-dev>
python -m fault_diagnosis.experiment evaluate --data <data> --model <model> --method llm --input-mode evidence --splits dev --out <base-evidence-dev>
python -m fault_diagnosis.experiment train --data <data> --model <model> --learning-rate 0.0001 --out <lora>
python -m fault_diagnosis.experiment evaluate --data <data> --model <model> --adapter <lora>/adapter --splits dev --out <lora-dev>
```

依据预登记协议决定是否需要第二个学习率；在查看 test/cross_engine 前把选型写入有哈希的文件。之后对固定方法使用 `--splits test,cross_engine`。不能按测试结果修改提示、规则或数据。生成出错、非法 JSON 或 unknown 均保留在主指标分母中。

## 本地服务与性能

```powershell
# 本轮测试前选出的是原序基础模型，不加载 adapter：
python -m fault_diagnosis.serving --model <model> --method llm --input-mode raw --batch-size 1
# TF-IDF 服务只载入自己训练、可信的本地 joblib：
python -m fault_diagnosis.serving --model <model> --method tfidf --classifier <tfidf-dev>/tfidf.joblib
python -m fault_diagnosis.benchmark_service --data <data> --model <model> --input-mode raw --out <新的性能目录>
python -m fault_diagnosis.check_service --data <data> --out <新的接口检查目录>
python -m fault_diagnosis.profile_model --data <data> --model <model> --out <新的trace目录>
python -m unittest discover -s fault_diagnosis/tests -v
```

服务只监听 `127.0.0.1:8765`。POST `/diagnose` 输入 `incident`、可选 `request_id` 与 `timeout_seconds`，返回 SSE accepted/token/result；POST `/requests/{request_id}/cancel` 请求取消。最多等待 8 项，单 GPU worker；满队列 429，重复 ID 409，非法输入 422。取消为协作式，当前 prefill 内核不可立即抢占；worker 真正退出后才处理下一项。完成后清除原文，仅保留有限状态与结果事件。

HTTP 评测只允许 loopback，并禁用环境代理，避免本机流量误入代理。训练集中按 token 长度选短、中、长三条，3 次预热，每并发 1/2/4 各 36 请求。保留每请求数据、失败率、p50/p95、排队、TTFT、TPOT、模型时间和显存；仅分类方法没有生成 token，其 TTFT/TPOT 记为 null。此短时回放不能代表生产 SLA。

可选 `--batch-size 4` 使用有界静态小批处理，收集窗口至少 5 ms；Windows 调度可能使实际等待更长。左侧补齐、每行独立 EOS/取消，但已经结束的行仍占据批张量，整批完成才发最终结果，不是连续批处理。`shared_batch_metrics=true` 的模型耗时和峰值显存为整批共享值，不能按请求相加。先运行 `check_batch --data <data> --model <model> --out <新目录>` 核对训练/开发输出，再以 `check_service ... --batch-check` 检查真实混合取消。本轮负载没有提速，默认保持 1。

Profiler 单独运行，保存 Chrome trace 与算子表；它的带探针耗时不能替代正式采样。`kv_logical_bytes` 为本模型 FP16 GQA 理论张量尺寸，不是 CUDA allocator 实测占用；peak_gpu_bytes 才是 PyTorch 峰值 allocated。服务尚无连续批处理、分页 KV、多租户认证或线上部署验证。

本机 PyTorch profiler 只支持 CPU activity；算子 CUDA event 计时不能充当 CUDA kernel 时间线。使用已安装 Nsight Systems 2023.2.3 取得真实 CUDA trace，命令如下（先停止测试服务释放显存；路径含空格时加引号）：

```powershell
nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none --capture-range=cudaProfilerApi --capture-range-end=stop --kill=false --output=<新的本地前缀> python -m fault_diagnosis.nsys_capture --data <data> --model <model> --out <新的run.json>
nsys stats --report=cuda_gpu_kern_sum,cuda_api_sum,nvtx_sum --format=csv --output=<新的CSV前缀> <本地前缀>.nsys-rep
python -m fault_diagnosis.analyze_nsys --sqlite <本地前缀>.sqlite --out <新的analysis.json>
```

这里只分析一个进程、一个受控请求；NVTX 按 CUDA launch correlation 关联 prefill/decode。kernel duration 的和不是墙钟耗时。原始 `.nsys-rep`/SQLite 可能带主机环境元数据，仅留本地；公开算子汇总、分析结果及原始文件 SHA256。PyTorch trace 先写系统临时盘再整文件复制，避免外置 exFAT 的小写入瓶颈。
