# 独立留出评测命题资料包

审查员可以先解压资料包，打开 `AUTHORING.md`，按证据组选择来源。包内包含历史计时表、Trace 可用字段、PyTorch 版本与锚点、可复制的来源 ID、题目和标签结构，以及评分口径。机器可读的 `evidence.json` 保留工具回执与完整精度，历史文件以提交固定的链接提供。题目和标注由审查端在私有目录编写，提交前仍执行正式预检和人工语义核对。[下载命题资料包](p80-evidence/holdout-authoring.zip)

| 资料范围 | 数量 |
| --- | ---: |
| 历史证据组 / 登记运行 | 7 / 73 |
| 固定来源 ID | 219 |
| PyTorch 2.7 小节 | 6 |
| 原生计时可用轮次 / 原始样本 | 97 / 4,850 |
| 保留原始记录的排除轮次 | 1 |
| 工具回执，其中 Trace / 比较 | 79，其中 4 / 2 |

一项历史 FFN 比较因记录中存在改动的工作树返回 `config_conflict`。包内保留该失败回执。两份早期原生 Trace 没有发布 kernel 区间并集和间隔指标，资料里明确标出缺失。61 条 eager 运行中，有 49 条提供原生逐轮计时。排除的 RTX 4070 Laptop 轮次保留与时钟顺序异常对应的原始 CSV 链接。

Windows 和 WSL 从登记资料独立核验同一 ZIP。演练从包中分别编写一份原生计时标注和一份官方文档标注，通过正式预检并生成冻结文件。把预检清单中的一个候选换成已进入开发集的运行后，导出被拒绝。两道题仅用于演练流程，独立留出题和人工盲评分数仍待提交。[核验回执](p80-evidence/windows-authoring-audit.json)

在仓库根目录运行。`$prepared` 指向从发布预检生成的目录，`$evidence` 指向对应的证据库。首条命令逐字节比对当前输入重建的 ZIP，第二条命令复现私有演练并输出汇总。

```powershell
& $py -m agent.holdout_authoring --root $evidence --prepared $prepared --verify agent/p80-evidence/holdout-authoring.zip
& $py agent/p80-evidence/audit.py --root $evidence --prepared $prepared --archive agent/p80-evidence/holdout-authoring.zip --output tmp/authoring-audit.json
```
