# 单任务证据导出与离线复核

普通 HTTP 任务结束后，客户端可以从本地 SQLite 日志导出一份独立 JSON。审查者可以在服务或模型停止后核对任务约束、终态、事件、工具回执、引用和缺证说明。

```powershell
python -m agent.task_evidence export --journal tmp/graph-task.sqlite --output tmp/graph-evidence.json
python -m agent.task_evidence verify --input tmp/graph-evidence.json
```

导出命令会打印整份文件的 SHA-256。若审查者已从独立渠道获得该值，可用 `--expected-sha256` 校验文件是否与原件相同。文件内的 SHA-256 用于检查内容一致性。

```powershell
python -m agent.task_evidence verify --input tmp/graph-evidence.json --expected-sha256 SHA256_FROM_EXPORT --root tmp/release-data
```

`--root` 指向与任务对应的已登记资料库，其中包含 `evidence.sqlite` 和 `corpus.sqlite`。验证器会重跑成功调用与可由资料库复现的失败调用，并逐条比对原始回执。结果中的 `skipped_non_catalog_failures` 标明无法这样复现的调用，例如当时的超时。

导出支持已完成逐条证据核对的 `answered`、`partial_answer` 和 `insufficient_evidence` 任务。日志须有服务端终态事件数与游标，早期缺少该回执的日志需要用当前客户端和服务重新执行原任务才能取得可核验回执。导出不会修改日志，也不会覆盖同名文件。证据文件不含会话令牌、服务地址、会话指纹或请求标识，仍包含原任务文本及工具回执，分享时应按原始资料的权限处理。

## 验证记录

集成探针用真实 HTTP 服务和客户端完成三个任务，关闭服务后再导出并验证。覆盖完整答复、部分答复和缺证答复，并检查删除工具事件、篡改缺证百分位、替换来源内容和移除旧日志终态回执的结果。来源内容的改动分别由外部 SHA-256 和本地资料库重跑发现。记录使用项目已登记的实验与 trace，未调用模型或新增 GPU 采样。[离线验证记录](../agent/p108-evidence/offline-verification.json)

Windows 和 WSL 的验证记录字节一致。每个任务都核对了 9 个事件、重跑了 2 项工具回执。三个任务分别包含 9、3、0 条引用。

```powershell
python agent/p108-evidence/probe.py --root tmp/release-data --output tmp/task-evidence-export.json
```
