# 复现入口

需要 Git、Python 以及本机 Ollama。实际记录使用 Windows Python 3.10.6、本地 Ollama 0.23.0 与 Qwen3 32B GGUF Q4_K_M。服务会按[固定模型配置](../../agent/RUNTIME.md)核对 digest。下面的命令从交付分支的仓库根运行。

## 准备证据与环境

```powershell
git fetch origin home/bootstrap experiment/p00-timing-protocol
New-Item -ItemType Directory -Force tmp | Out-Null
py -3.10 -m venv tmp/release-venv
$py = "tmp\release-venv\Scripts\python.exe"
& $py -m pip install --require-hashes -r agent/service-requirements.lock
& $py -m agent.prepare_demo --docs-via-curl --output tmp/release-data
```

准备命令从固定 Git 提交读取两份测量发布和对应源码，重算统计，再构建官方文档库。四份 PyTorch 2.7 页面按正文、标题与锚点的哈希核对，发布快照和实际下载的 HTML 哈希分别记录。正文或引用段落变化会中止准备。在线路径用 curl 从官方域名下载，输出目录须为新目录。已有文档缓存时，可使用 `--doc-cache <缓存目录> --offline-docs`。Linux 可用 Python 3.12 虚拟环境。在 WSL 读取 Windows 创建的 Git worktree 时，可用 `--repo` 指向同项目的常规检出。[从空目录重建记录](artifacts/prepared-live.json)

## 运行同一套演示

```powershell
& $py -m agent.service --store tmp/release-tasks.sqlite --root tmp/release-data --db tmp/release-data/evidence.sqlite --corpus tmp/release-data/corpus.sqlite --telemetry-file tmp/release-agent-spans.jsonl
```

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

独立留出由审查端按[冻结和评审流程](../../agent/EVAL_SPLIT.md)保管题目。容器启动与向量后端复核见[部署文档](../../deploy/README.md)。
