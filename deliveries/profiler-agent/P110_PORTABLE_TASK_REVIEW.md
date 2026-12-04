# 将单任务原始回执纳入审查交付

一次运行完整交付命令，会启动临时 HTTP 服务，通过客户端保留任务事件，在服务关闭后导出单任务 JSON，并将这些原件纳入第七版审查 ZIP。同一个包覆盖完整、部分和缺证答复，也保存模型重试耗尽、HTTP 502、启动前取消和等待期间取消的回执。重试耗尽用两个独立登记的任务复现。

离线核验器逐份核对预定问题、终态、引用、SSE 事件和工具回执。10 条工具回执与包内已核对的 Trace 或历史计时比较结果一致，其中 3 条计时回执所依据的历史 CSV 也在包内。正式交付仅打包固定的公开测试题及其回执。创建回执时用本机模型协议替身，没有新增 GPU 采样，也不产生独立诊断准确率。

完整交付包含 8 份单任务回执、78 个事件。禁用网络与子进程后，验证器仍能从 ZIP 复核。改写 Trace 来源注释、更换任务问题、交换故障与取消文件，再重算各层 SHA-256，三组对照均未通过。上一版候选的 ZIP 已从 CI 下载并按原候选提交完成兼容性复核。[上一版归档](https://github.com/ClareXUse/bert-ffn-cuda-lab/actions/runs/47111193523/artifacts/15723406134) · [复核结果](p110-evidence/offline-verification.json)

```powershell
python -m agent.reviewer_delivery --output tmp/reviewer-delivery
python -m agent.review_packet verify --packet tmp/reviewer-delivery/profiler-review-packet.zip --sha256 $archiveSha --commit $candidateCommit
python deliveries/profiler-agent/p110-evidence/rehearse.py --packet tmp/reviewer-delivery/profiler-review-packet.zip --sha256 $archiveSha --commit $candidateCommit --output tmp/portable-task-verification.json
```

`$archiveSha` 和 `$candidateCommit` 取自候选 CI 的交付记录。完整安装与准备命令见[复现入口](REPRODUCE.md)。
