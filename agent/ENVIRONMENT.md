# RTX 3090 开发环境核查

2026-12-02，P01 在 RTX 3090 开发端执行。Windows 为驱动及现有 Ollama 宿主，BERT 计时和 Agent 数据开发使用独立的 Ubuntu WSL2 环境。

| 检查项 | 实测 |
|---|---|
| GPU | NVIDIA GeForce RTX 3090，24 GiB，驱动 596.49 |
| WSL | WSL 3.0.5，Ubuntu 26.04.1 LTS，内核 6.18.58.1 |
| 资源 | WSL 内存 31.25 GiB，检查时约 30.3 GiB 可用。Windows 系统卷约 99.2 GiB 可用，项目卷约 25.7 GiB 可用 |
| 现有 BERT 环境 | Python 3.12.16，PyTorch 2.7.1+cu126，Transformers 4.57.6，safetensors 0.8.0 |
| Agent 环境 | 新的 Python 3.12.16 虚拟环境，5 个带哈希的固定依赖，uv 依赖检查通过 |
| SQLite | SQLite 3.54.1，内存库创建 FTS5 表通过 |
| PostgreSQL / pgvector | Windows 与 WSL 未发现本地 PostgreSQL 命令，常用 5432 端口未发现本地监听。后续部署与查询留待实测，M1 先使用 SQLite |

复核第二轮 55 个任务的计划及计时汇总位置。五份原始 trace 均可解析，并逐份复核字节数、SHA256 与 kernel 数。原始文件保留在执行端，Git 中的二轮报告带有公开给项目审查的摘要和 [trace 清单](../reports/round02/3090-validation/trace-manifest.json)。

| trace 配置 | 文件字节数 | CUDA kernel 数 |
|---|---:|---:|
| encoder B1/S512 FP32 | 3537534 | 639 |
| encoder B8/S32 FP32 | 3875526 | 750 |
| FFN B8/S512 FP32 | 84311 | 15 |
| FFN B1/S128 FP32 | 87608 | 15 |
| encoder B1/S128 FP16 | 3466466 | 675 |

Windows Ollama 0.23.0 的回环地址已完成一次真实生成。使用已安装的 `qwen3:32b`，GGUF Q4_K_M，32.8B 参数，模型摘要 `030ee887880fc378860c2dd35101da424377520441ae4bfe7be6deff8ade7840`。请求为 `POST /api/generate`，提示词 `Reply with the single word READY.`，关闭流式和思考，`num_ctx=1024`、`num_predict=12`、`temperature=0`、`seed=2026`、`keep_alive=0`。得到 `READY` 和 `done_reason=stop`，23 个输入 token、2 个输出 token，总耗时约 41.21 秒，其中加载约 41.08 秒。服务日志记录了 65/65 层 GPU offload，结束后 `/api/ps` 无驻留模型。短请求在两批 BERT 计时结束后发送。WSL 回环地址直连同端口实测失败，后续真实工具循环优先在 Windows 侧访问该服务，跨系统连接与工具调用仍待验证。

从仓库根目录复现 Agent 依赖与 SQLite 检查：

```bash
uv venv --python 3.12.16 .venv
uv pip sync --require-hashes --python .venv/bin/python agent/requirements.lock
uv pip check --python .venv/bin/python
.venv/bin/python -c 'import sqlite3,pydantic; db=sqlite3.connect(":memory:"); db.execute("CREATE VIRTUAL TABLE probe USING fts5(body)"); print(sqlite3.sqlite_version,pydantic.__version__)'
```
