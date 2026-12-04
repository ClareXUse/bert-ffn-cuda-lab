# 复现入口

从包含本页的交付分支仓库根开始。准备证据与公开评测包需要 Git、Python 和 curl。需要实际评测时再启动本机 Ollama，按[固定模型配置](../../agent/RUNTIME.md)准备 Qwen3 32B GGUF Q4_K_M。预检可单独核对现有 Ollama 的型号、digest 和参数。

## 一次运行完整审查交付

准备下方列出的 Git 对象和锁定依赖，在工作区的跟踪文件处于干净状态时运行以下命令。它重建证据，检查 HTTP、MCP、SSE、就绪状态和重试，并封存经过复核的页面、公开题及原始回执。

```powershell
& $py -m agent.reviewer_delivery --output tmp/reviewer-delivery
```

临时服务使用回环模型替身。已有证据时可加 `--evidence <目录>`，已有固定文档缓存时可加 `--doc-cache <目录>`。交付目录包含 `PREVIEW.html`、`profiler-review-packet.zip` 和 `packet-verification.json`，其中记录构建所用提交及压缩包 SHA-256。`sse-admission.json` 记录五会话突发及断线恢复，`model-isolation.json` 记录独立实例的并行完成与故障隔离。包内还包含任务库恢复、客户端终止和重连的原始回执，以及从客户端日志导出的答复和故障证据。CI 使用同一入口。[完整交付验证](P71_REVIEW_DELIVERY.md) · [事件流实测](../../deploy/P72_SSE_ADMISSION.md) · [双实例实测](../../deploy/P73_MODEL_ISOLATION.md) · [离线恢复审计](P94_DURABLE_RECOVERY_PACKET.md) · [单任务原始回执](P110_PORTABLE_TASK_REVIEW.md)

## 运行审查预览

按下方步骤准备 Git 对象与锁定依赖后运行以下命令。它重建登记的只读证据，启动临时回环服务，核对 HTTP/MCP、SSE 和公开评测包，并保存计时比较、缺证拒答和部分 Trace 应答。完成后停止临时服务。浏览器可离线打开输出目录中的 `PREVIEW.html` 查看结论、工具轨迹和原始回执。`PREVIEW.md` 提供简要列表，`preview.json` 包含评测指纹和回执哈希。

```powershell
& $py -m agent.reviewer_preview --output tmp/reviewer-preview
```

机器能读取固定 Git 发布对象时，默认通过 curl 取得 PyTorch 文档。有已验证文档缓存时加 `--doc-cache <缓存目录>`，或用 `--evidence <已准备的证据目录>` 省去重建。默认在隔离的子进程中断开模型端点。加 `--with-model` 会实际使用并验证本机固定模型，同时运行已知三源诊断题。每次使用新的输出目录。[预览实测](P59_REVIEWER_PREVIEW.md)

可从已有预览目录独立生成证据页。生成前核对回执哈希、评测配置、工具计数和 SSE 事件顺序。

```powershell
& $py -m agent.preview_report --preview tmp/reviewer-preview --output tmp/reviewer-evidence.html
```

`Profiler validation` 的 `release-preview` 作业从浅检出补齐登记证据的 Git 历史，在线重建文档和索引，检查回环服务，并从保存的回执重新生成 HTML 后逐字节比较。可在对应 Actions 运行的工件中下载 `profiler-review-preview`。队列和 Trace 问法对照使用本地模型替身，发布预览及原生计时探测隔离实际模型。

## 离线核验发布工件

从候选提交对应的 CI 工件取出 `profiler-review-packet.zip`，在对应候选的代码和锁定的 Python 环境中运行以下命令。校验会核对公开题和标签的指纹、重放回执并逐字节重建 HTML。ZIP 包含两批 BERT 原始 CSV、单任务导出回执，以及近期 15 个 Trace、原生计时和批次诊断任务的 HTTP/SSE 记录。检查器复算两批 CSV，并把任务输出绑定到候选提交中已核对的登记回执。校验无需外部证据数据库、Git 远端、Ollama 或网络连接。[跟随候选提交核验](P89_CANDIDATE_REVIEW_PACKET.md) · [原始采样复算](P90_OFFLINE_RAW_TIMING.md) · [近期诊断离线核验](P127_OFFLINE_SCOPED_DIAGNOSTICS.md)

```powershell
& $py -m agent.review_packet verify --packet tmp/profiler-review-packet.zip --sha256 $expectedArchiveSha --commit $expectedCandidateCommit
```

将 `$expectedArchiveSha` 设为 CI `Build and replay the full reviewer delivery` 步骤公布的 `archive_sha256`，将 `$expectedCandidateCommit` 设为 PR 候选提交的完整 SHA。压缩包中的 `PREVIEW.html` 可直接用浏览器打开。使用新输出文件并加 `--output` 可保存核验摘要。

## 准备证据与环境

```powershell
git fetch --no-tags origin main home/bootstrap experiment/p00-timing-protocol
New-Item -ItemType Directory -Force tmp | Out-Null
py -3.10 -m venv tmp/release-venv
$py = "tmp\release-venv\Scripts\python.exe"
& $py -m pip install --require-hashes -r agent/service-requirements.lock
& $py -m agent.prepare_demo --docs-via-curl --output tmp/release-data
```

准备命令从固定 Git 提交读取 RTX 3090 两批测量、Windows 与 WSL 原生基线和 RTX 4070 Laptop 历史诊断发布，构建 SQLite 证据索引和文档库。四份 PyTorch 2.7 页面按正文、标题与锚点核对。如果有一份由已验证在线重建产生的 `doc-cache/`，可将最后一行换为 `python -m agent.prepare_demo --doc-cache <缓存目录> --offline-docs --output tmp/release-data`。Windows 命令中的 `python` 可用已创建的 `$py`。输出目录须为新目录。Linux 可用 Python 3.12，执行 `python3.12 -m venv tmp/release-venv` 后使用 `tmp/release-venv/bin/python` 安装同一份依赖并运行命令。

服务需要对照 PyTorch 2.6 与 2.7 的 Profiler 文档时，使用 `--with-profiler-2-6` 准备独立的证据目录，再把服务的 `--root`、`--db` 和 `--corpus` 指向该目录。发布预检与独立评测继续使用上一条命令准备的证据快照。[跨版本文档验证](../../agent/P144_PROFILER_DOCUMENT_RELEASES.md)

```powershell
& $py -m agent.prepare_demo --docs-via-curl --with-profiler-2-6 --output tmp/release-data-versioned
```

复核 RTX 3090 的 Windows Profiler 采集时，可再加 `--with-profiler-2-5-1`。该选项加入锁定到 v2.5.1 发布提交的 Profiler API 原文件和 Kineto 构建片段。服务使用这个证据目录时，可对照实际采集记录和对应构建条件。[Windows 采集诊断](../../agent/P145_WINDOWS_CAPTURE_BUILD_EVIDENCE.md) · [失败采集与成功 Trace 的并排核验](../../agent/P146_PAIRED_CAPTURE_OBSERVATION.md)

```powershell
& $py -m agent.prepare_demo --docs-via-curl --with-profiler-2-6 --with-profiler-2-5-1 --output tmp/release-data-profiler-diagnosis
```

排查 PyTorch 1.11.0 的采集窗口时，可用 `--with-profiler-1-11` 加入该发布版本的调度、步进及 Autograd 退出源码。服务读取这一证据目录后，可以核对明确给出的调度参数，并指出复现实际采集原因需要的证据。[1.11.0 诊断实测](../../agent/P150_PROFILER_111_SCHEDULE.md)

已有 Kineto 原始 Trace 时，可用 `python -m agent.trace_window_audit` 核对文件哈希，区分采集窗口、主机提交和 GPU 执行。指定 `--range` 时以主机标记名称选取区间，详情见实测命令和逐项回执。[原始 Trace 窗口审计](../../agent/P151_RAW_TRACE_WINDOWS.md)

查询已登记的 Trace 时，可向 Agent 提供完整运行 ID，并要求核对采集窗口和对应主机标记。工具 `summarize_trace` 使用 `view=window`，可通过 `annotation` 选择登记的标记。重建证据目录后，可用下列报告中的命令复跑工具、离线回放和本地 HTTP 测试。[登记窗口验证](../../agent/P152_REGISTERED_TRACE_WINDOWS.md)

同一问题可再指定 PyTorch 文档版本和 Profiler API，例如独立 FFN 的采集窗口和 PyTorch 2.7 的 `export_chrome_trace`。可用默认资料库和加入 2.6 资料的目录验证完整答复、版本缺证和部分回答。[Trace 窗口与文档联合核验](../../agent/P153_TRACE_WINDOW_DOCUMENTS.md)

联合诊断的只读工具故障可以在调用预算内重试一次。下列复现记录包含真实子进程超时、持续故障下的部分答复、保存待重试状态后的恢复，以及总时限检查。[联合诊断恢复实测](../../agent/P154_TRACE_WINDOW_RECOVERY.md)

导出联合诊断的任务包后，离线校验会核对重试涉及的工具回执和恢复检查点。摘要可查看引用来自哪次调用，以及恢复时已有多少次调用完成。[重试记录导出与回放](../../agent/P155_PORTABLE_WINDOW_RECOVERY.md)

只需要审查预览时，安装锁定依赖后直接运行预览命令。后续分步命令可用于复核中间产物。

## 生成并核对公开评测包

```powershell
& $py -m agent.release_preflight --root tmp/release-data --output tmp/release-preflight
```

命令将 156 道公开题从 24 组题目与标签合并到 `development/`，核对数值标签、Trace 和计时部分应答的字段范围、指定缺证回执、工具回执和候选证据指纹。还会导出可直接用于冻结的 `evaluation-config.json` 和 `rubric.md`。`preflight.json` 保存预检结果和现有登记证据的开发覆盖情况。已有 Ollama 时可在同一命令添加 `--check-model`。该选项只检查模型配置。预检失败时使用新目录记录重试。[常用轮次和形状表达](../../agent/P125_NATIVE_ROUND_PHRASING.md) · [分协议复算组内差异](../../agent/P128_SEPARATE_PROTOCOL_COMPARISONS.md) · [组内对照的部分应答](../../agent/P129_PARTIAL_PROTOCOL_EVIDENCE.md)

## 验证正在运行的服务

在仓库根目录打开一个终端，启动本机 API。

```powershell
$py = "tmp\release-venv\Scripts\python.exe"
& $py -m agent.service --store tmp/release-tasks.sqlite --root tmp/release-data --db tmp/release-data/evidence.sqlite --corpus tmp/release-data/corpus.sqlite --telemetry-file tmp/release-agent-spans.jsonl
```

在同一仓库根目录另开一个终端，执行预检和服务烟测。服务预检校验运行中的 HTTP/MCP、文档及计时证据、跨会话访问和 SSE 取消。两次预检使用不同的输出目录。

```powershell
$py = "tmp\release-venv\Scripts\python.exe"
& $py -m agent.release_preflight --root tmp/release-data --output tmp/release-service-check --service-url http://127.0.0.1:8765
```

## 发布候选的开发题消融

用当前发布 Agent 和同一份公开题目比较代码工具、已审阅案例提示及文档检索策略。结果包保留原始模型和工具轨迹，可以离线重算逐题分数及耗时。重新生成模型答案还需要固定的本机模型与混合检索环境。[结果和复现参数](../../agent/P79_RELEASE_ABLATION.md)

发布候选还使用固定模型执行了 12 道公开题的成对对照，并对其中三道题移除结构化参数复测。可以离线重算分数和回源复查工具收据。[题面取证和开发对照](../../agent/P137_PROSE_SOURCE_SCOPE.md) · [双协议计时的固定工作流复测](../../agent/P138_FIXED_PROTOCOL_PARITY.md)

P139 使用固定模型跑完当时的 153 道公开开发题。两版均保存逐题轨迹，可用各自的实现离线重算分数。P149 对比运行新增的三道 Profiler 诊断题，补充了逐周期导出和回调证据。[完整公开开发复测](../../agent/P139_FULL_DEVELOPMENT_REPLAY.md) · [改写问法与计时口径复测](../../agent/P140_CLOCK_WORDING.md) · [请求冲突与澄清回执](../../agent/P141_SCOPE_CLARIFICATION.md) · [澄清后的版本覆盖](../../agent/P142_DOCUMENT_VERSION_COVERAGE.md) · [Profiler 周期诊断](../../agent/P149_PROFILER_CYCLE_DIAGNOSIS.md)

## 审查端独立评测

独立命题者可从候选 CI 的 `profiler-holdout-authoring` 工件取得 `holdout-authoring.zip`。按下方命令核验后，解压并用浏览器打开 `AUTHORING.html`。页面可以离线检索登记证据，把选定的计时轮次、Trace 指标或官方文档事实加入标注，并导出 `questions.json` 和 `labels.json`。针对两份指定 Trace，可用 `trace_numbers` 逐运行标注指标，并在完整 JSON 中用 `trace_pair_gaps` 标注各自的缺证。针对明确接受部分结果的旧协议与 P00 对照，可在完整 JSON 中用 `within_protocol_gaps` 按批次标注缺证。离开页面前，请把草稿保存到审查端的私有目录。浏览器先检查格式，导出后继续运行下面的正式预检。[候选命题资料清单](preflight-manifest.json) · [离线演练与校验](../../agent/P116_OFFLINE_HOLDOUT_AUTHORING.md)

将下载的 ZIP 放在 `tmp/downloads`。使用同一候选提交的仓库和 Python 环境，`--published` 会从候选清单核对压缩包、评测配置、证据快照及评分口径。校验可离线运行。已有证据库并需要重新导出时，运行最后一条命令。

```powershell
& $py -m agent.holdout_authoring --inspect tmp/downloads/holdout-authoring.zip --published
& $py -m agent.holdout_authoring --root tmp/release-data --prepared tmp/release-preflight --output tmp/holdout-authoring.zip
```

命题前查看公开预检的 `preflight.json`。其中 `holdout_evidence_coverage.authoring_groups` 按原始证据分组列出可用于命题的运行和模式。当前清单有七组、73 条运行。具有相同物理分片的输入形状共用一组，原 FP32 与对应的时钟复测归在同组。检索目标中登记的实验也纳入冻结隔离。[登记证据清单与隔离复核](../../agent/P75_HOLDOUT_INVENTORY.md) · [新增早期基线](../../agent/P76_LAPTOP_NATIVE_EVIDENCE.md)

`holdout_evidence_coverage.documentation_facts.authoring_sources` 列出尚未用于公开开发题的六条 PyTorch 2.7 文档事实与证据锚点。引用或检索同一登记小节的其他段落时，也按同一小节做拆分检查。[官方文档来源与复核](../../agent/P77_OFFICIAL_DOCUMENT_HOLDOUT.md)

以下例子使用 PowerShell。`$private` 是审查端持有的目录，保存独立题目 `questions.json` 和标签 `labels.json`。公开开发包来自上一节。第一条预检命令生成私有报告，复核 `case_checks`、措辞相似和未类型化来源重叠后，再用第二条命令冻结。任何硬性检查失败都会阻止生成冻结文件。若命令退出码非零，先处理报告中列出的项目再继续。[分组与评审约定](../../agent/EVAL_SPLIT.md) · [隔离检查范围](../../agent/P48_HOLDOUT_EVIDENCE_ISOLATION.md)

刚拿到题目和标注时，可以先只做格式检查。命令使用正式冻结的题目和标签模型，无需准备索引或启动模型。私有报告定位文件、记录位置和字段，并列出题目与标签 ID 关联错误。格式通过后再执行证据预检。[格式检查实测](../../agent/P81_HOLDOUT_INPUT_CHECK.md)

```powershell
$private = 'D:\review-private'
& $py -m agent.holdout_input_check --questions "$private/questions.json" --labels "$private/labels.json" --report "$private/input-check.json"
```

冻结前查看私有报告的 `expected_outcomes` 和 `overlap.within_holdout`。前者按完整回答、部分回答和证据不足统计题数。后者列出留出题内部共用声明分组、来源 ID 或登记证据身份，以及措辞接近的题对。不同输入形状共用同一份平台精度 CSV 时，会在 `native_publication_slice` 体现。请结合问题类型检查证据集中度和跨语言近重复。正式发布汇总中的 `holdout_evidence_coverage` 对每类标识只公布涉及题数、不同标识数和单个标识覆盖的最大题数。[来源集中度演练](../../agent/P78_HOLDOUT_COVERAGE.md)

混合计时的预检会从同一登记比较重放可回答字段、缺失字段和归因限制。正式执行读取冻结承诺所用的发布配置，并同时核对当前模型、证据、公开开发包和评分口径。需要更新模型或口径时，用新发布配置和私有输出目录重新预检与冻结。[冻结流程实测](../../agent/P68_HOLDOUT_INTAKE.md)

```powershell
$preflight = 'tmp/release-preflight'
$private = 'D:\review-private'
& $py -m agent.reviewer_preflight --root tmp/release-data --prepared "$preflight" --questions "$private/questions.json" --labels "$private/labels.json" --report "$private/intake.json"
# 完成人工核对后生成冻结承诺。
& $py -m agent.reviewer_preflight --root tmp/release-data --prepared "$preflight" --questions "$private/questions.json" --labels "$private/labels.json" --report "$private/intake-final.json" --freeze "$private/freeze.json"
& $py -m agent.evaluate_answers --root tmp/release-data --db tmp/release-data/evidence.sqlite --corpus tmp/release-data/corpus.sqlite --split holdout --questions "$private/questions.json" --labels "$private/labels.json" --dev-questions "$preflight/development/questions.json" --dev-labels "$preflight/development/labels.json" --rubric "$preflight/rubric.md" --manifest "$private/freeze.json" --output "$private/run"
& $py -m agent.blind_review export --run "$private/run" --rubric "$preflight/rubric.md" --freeze "$private/freeze.json" --reviewer-id reviewer-a --origin independent_human --output "$private/blind-a"
& $py -m agent.blind_review export --run "$private/run" --rubric "$preflight/rubric.md" --freeze "$private/freeze.json" --reviewer-id reviewer-b --origin independent_human --output "$private/blind-b"
```

将各自包中的 `share/` 私下交给对应的评审人。打开 `review.html`，按页面上的评分口径核对问题、答案和引用。评审人可分次导出已完成的条目，并在下次打开同一评审页时载入续评。收到评分后，审查端保留原发包目录，重放封存结果及其证据，再附回评分并生成聚合汇总。[离线评审页](../../agent/P74_BLIND_REVIEW_PAGE.md)

同一评审包收到多份续评文件时，为每份文件重复传入 `--blind-review`，沿用原发包目录和评审来源。审计会合并相同姓名下的评分，每个条目只计一次。多份回执对同一条目的评分或备注有出入时，请评审人确认并提交一份包含修订结果的最终文件。[48 个开发结果的续评演练](../../agent/p91-evidence/quorum-rehearsal.json)

审查端核实每位评审人的独立性，为其分配稳定私有代号，并在回执中使用一致的评审名。同名人员可在审查端使用可区分的私有评审名。跨包姓名、代号或评审来源发生冲突时，审计保留已签收评分，独立共识按身份关联一致的评分计算。公开汇总中的 `independent_identity_conflicts` 只给出受影响的代号数、评分数和结果数。[身份关联与冲突演练](../../agent/P114_INDEPENDENT_REVIEW_IDENTITIES.md)

```powershell
& $py -m agent.release_evaluation --run "$private/run" --prepared "$preflight" --questions "$private/questions.json" --labels "$private/labels.json" --freeze "$private/freeze.json" --evidence-root tmp/release-data --blind-review "$private/blind-a" "$private/returned-a.json" independent_human --blind-review "$private/blind-b" "$private/returned-b.json" independent_human --require-ready --output "$private/release-summary.json"
```

汇总包括可复算的质量指标、延迟、调用成本、缺评和分歧。确定性对照按预期完整回答、部分回答或拒答拆分，双方都失败的题也计入分母。完整的人工共识成对对照另行记录。发布评测报告时用 `--require-ready` 检查计划的 40 道题和共识覆盖。检查 Agent 候选时用 `--require-candidate-ready`。候选须完成登记证据复算，须有可答题通过逐题评分和双人盲评，且没有已确认的关键证据违规。两种检查未通过时都保留汇总并返回退出码 3。校验失败返回退出码 2，命令不生成汇总。审查端核实参与者和来源，留存原始数据。[候选验收演练](../../agent/P122_CANDIDATE_ANSWER_GATE.md) · [双人盲评](../../agent/P38_REVIEW_QUORUM.md)

`candidate_task_evidence` 单独报告候选通过的可答题数，可答题含预期完整回答和部分回答。评审共识完成后，`review.holdout_pairwise_by_expected_outcome` 展开各类题目的成对结果。查阅 `both_pass` 可得成本对照的分母。耗时、工具及 token 只在双方都通过的相同题目上比较。[配对结果及成本复算](../../agent/P115_PAIRED_HOLDOUT_UTILITY.md)

需要逐项追查数值时，追加 `--private-numeric-details "$private/numeric-findings.json"`。审查端保存这份明细。明细含题目 ID、预期与实际数值、工具事件序号、回执哈希和原始来源哈希。公开汇总只发布各策略的计数。候选对同口径目标报出的数值、单位或分母存在冲突时，候选门槛不通过。漏报计入整题失败和独立的漏报项。[数值回执审计](../../agent/P101_NUMERIC_EVIDENCE_AUDIT.md)

`--evidence-root` 会对照冻结配置绑定的证据快照，重新执行可复算的只读工具，并逐项比对封存回执。汇总用 `registered_receipt_verification` 标记检查状态，用 `evidence_quality.registered_receipts_by_arm` 分策略记录匹配数及未从目录复算的工具事件数。缺少登记证据复算时，汇总中的候选状态始终为待验收。命令的退出码按所选检查判定。[登记证据复算与故障注入](../../agent/P121_REGISTERED_RECEIPT_EVALUATION.md)

## P13 开发演示与测试

在另一个终端使用同一个解释器执行下列命令。各场景的完整原始轨迹写入本地 `raw/`，同目录上层为脱敏的可审查副本。若场景失败，保留此次输出，用另一个目录记录下一次执行。

```powershell
& $py -m agent.demo --root tmp/release-data --db tmp/release-data/evidence.sqlite --corpus tmp/release-data/corpus.sqlite --output tmp/release-demo
& $py -m agent.observability --receipt tmp/release-demo/raw/joint-p00.json --output tmp/release-p00-replay.json
& $py -m unittest discover -s tests
& $py -m unittest discover -s agent/tests
& $py -m unittest discover -s agent/service_tests
```

要核对来源，先看联合回答的 `answer.references` 中固定提交与文档锚点，再看其审查记录。近 2.72 ms 与 1.31 ms 的对照可用[数值审计](../../agent/p11-evidence/development-target-audit.json)验证采样口径。工具超时的两次实际调用在 `tool-recovery.json`，按回放与模型生成分别观察。

要比较自主策略与服务实际的取证策略，可在相同证据目录下执行同模型评测。该命令会先核对已登记数值目标。

```powershell
& $py -m agent.evaluate_answers --root tmp/release-data --db tmp/release-data/evidence.sqlite --corpus tmp/release-data/corpus.sqlite --questions agent/eval/guided-questions.json --labels agent/eval/guided-labels-v2.json --output tmp/release-study --arms agent agent_release
```

容器启动与向量后端复核见[部署文档](../../deploy/README.md)。本轮空检出验收见[交付预检报告](../../agent/P36_RELEASE_PREFLIGHT.md)。
