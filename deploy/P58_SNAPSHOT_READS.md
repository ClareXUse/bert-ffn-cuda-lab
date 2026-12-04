# 快照内去重读取证据文件

RTX 3090 原生基线按输入形状登记，同一平台和精度下有多条记录引用同一份 CSV。快照现在在每次调用里只读取同一登记路径一次，保存文件大小和 SHA256。各条逻辑记录仍按原有顺序贡献各自的摘要。可移植快照逐条按登记的大小和哈希验证，共用文件中的冲突登记仍会被拒绝。每次新调用都会重新读文件。[实现](../agent/tasks.py)

用当前证据库比较旧版和新版算法。两种算法面对同一套代码和数据生成相同指纹。每次快照中，422 条逻辑引用指向 288 个路径，文件打开数从 422 次降至 288 次，报告文件读取量从 4.60 MB 降至 1.30 MB。索引本身的读取依然执行。

| 环境与快照类型，各 16 轮交替顺序 | 旧版 P50 | 新版 P50 |
| --- | ---: | ---: |
| Windows 运行时快照 | 140.54 ms | 100.75 ms |
| Windows 可移植快照 | 151.17 ms | 109.39 ms |
| WSL 运行时快照 | 20.34 ms | 14.29 ms |
| WSL 可移植快照 | 27.28 ms | 19.54 ms |

以上耗时衡量快照函数，使用操作系统文件缓存。Windows 和 WSL 分别完成真实 HTTP 验证，在隔离证据库中等长修改一个共享 CSV 并恢复其修改时间，旧任务重新提交时收到 `source_changed`，可移植核验返回 `integrity_error`。原证据库保留。两平台各通过 199 项测试。[逐轮测量与 HTTP 结果](../agent/p58-evidence/results.json) · [跨平台核验](../agent/p58-evidence/verification.json)

```powershell
python agent/p58-evidence/probe.py --root tmp/release-data --workdir tmp/p58-isolated --output tmp/p58-results.json --repeats 16
```
