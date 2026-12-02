# P07 逐条核对的使用方式

在 [Windows 运行环境](RUNTIME.md) 中打开 `--verify-claims`。模型仍然选择何时查询及用哪些只读工具。它提交结构化候选陈述，控制器校验后生成最终文字。带 `--cohort` 和 `--docs-version` 时，对应工具先按指定范围检查参数。本阶段验证的事实类型包括 CUDA Graph 提交机制、两套计时协议和已复算的三个计时统计字段。

```powershell
$env:PYTHONUTF8 = '1'
.venv\Scripts\python.exe -m agent.runtime --verify-claims --root tmp/evidence --db tmp/evidence.sqlite --corpus tmp/corpus.sqlite --cohort 3090-round02-20261201-01 --docs-version 2.7 --require-source experiment --require-source code --require-source official_docs --out tmp/p07-question.json --question "核对第二轮 FP16 encoder B1/S128 的 eager 与 Graph 计时，以及旧协议和 CUDA Graph 提交机制。"
.venv\Scripts\python.exe -m agent.smoke_runtime --suite p07 --root tmp/evidence --db tmp/evidence.sqlite --corpus tmp/corpus.sqlite --out tmp/p07-new
```

测量陈述使用 compare_runs 的实际工具回执，并核对批次、案例、预热和字段。单位、值和分母按声明精度校验，显示精度为二至六位小数，采用十进制四舍五入。相对变化的分母来自基线进程 P50 中位数，引用同时覆盖两组 CSV。输出附两组测量条件、相关限制以及未舍入的数值。模型提出确定因果收益时，校验器拒绝该陈述。

引用必须来自同次任务的成功工具结果。实验文件与源码摘录在工具侧校验哈希，官方机制陈述只接受已固定的 PyTorch 2.7 页面、小节及摘录哈希。协议陈述检查与该批次关联的源码。P00 还核对两种模式的元数据阶段和对应源码版本。模型引用过宽、误用批次或数字有误时会收到具体反馈，修复次数有上限。假设和建议实验单列为未验证提议。逐条语义核对仍保留人工审查字段。

## 审阅案例

[当前案例库](reviewed_cases.json)只有两条已经有独立复核依据的计时案例。CLI 可用 `--reviewed-cases agent/reviewed_cases.json --protocol round02-legacy` 加入提示，并要求明确批次。候选、批准和撤销是版本化记录。只有当前版本批准、且批次和协议同时匹配的记录会进入提示，历史记录保留。提示仅用于引导检索，事实引用仍须来自本次工具。模型没有登记或批准案例的工具。

```powershell
.venv\Scripts\python.exe -m agent.review_cases
.venv\Scripts\python.exe -m agent.review_cases --file agent/reviewed_cases.json --append tmp/reviewed-revision.json --out tmp/updated-cases.json
```

第二条命令由维护者使用，写入新文件。批准或撤销版本必须指定审查者与审查记录。候选版本保留给人工审查，运行会话内容不写入案例库。
