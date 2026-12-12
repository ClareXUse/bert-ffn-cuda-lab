# GPU 故障诊断实验

当前已完成 673 条推理引擎候选的历史核验、108 条全文复核，冻结 38 条两类候选原因数据。训练/开发/测试/跨引擎分别为 18/5/5/10 条，按 35 个问题组隔离，TensorRT-LLM 整体留出。规则、TF-IDF 开发集对照和 TF-IDF HTTP 回放已运行；模型训练结果以后续实测报告为准。

首批 100 条 D0/D1 初审是历史快照：当时 28 条全文、72 条片段、0 条可训练，不与后续 38 条混称。新一轮只使用未经编辑的初始正文；保留作者标签及逐条支持，助手复核不是独立专家验收。小样本二分类不代表完整 28 类根因任务。

参见 [冻结协议](EXPERIMENT_PROTOCOL.md)、[运行说明](RUNBOOK.md)、[首轮索引与结果](reports/2026-12-12-adaptation/)、[历史数据卡](dataset_card.md) 和 [历史初审](reports/2026-12-12/data_audit.md)。原始响应、权重和 adapter 放仓库外，公开目录只有代码、索引和汇总。

```powershell
python -m venv <独立环境目录>
<独立环境目录>/Scripts/python -m pip install -r fault_diagnosis/requirements-data.txt

# 使用已固定的100条公开问题索引，重取新快照；不要覆盖历史目录。
python -m fault_diagnosis.collect_pilot --selected-index fault_diagnosis/reports/2026-12-12/pilot_index.jsonl --out <新私有数据目录>

# 原始候选池可用时，--index 会按固定 seed 重新抽样。
python -m fault_diagnosis.data_audit --snapshots <私有数据目录>/snapshots.jsonl --out <新的审计目录>
python -m unittest discover -s fault_diagnosis/tests -v
```

GitHub API 使用已有 Git credential helper（禁止交互登录），不输出或落盘凭据；无凭据时用公开请求配额。评论按页读取，原始响应与 receipt 保存 SHA256；失败记录保留，重跑只能复用字节校验通过的缓存。Stack Exchange 批量取得题目及采纳答案，遵守 API backoff；本轮采纳答案仅作 silver 解答，未生成根因标签。

`review_packet` 仅打印带原文字符区间的片段，不能代替全文验收。`verify_pilot` 在本地核对原始哈希、冻结 ID、作者分类及复核记录：

```powershell
python -m fault_diagnosis.verify_pilot --root <私有数据目录> --taxonomy <固定作者仓库>/dataset.csv --reviews <私有复核文件>/case_review.jsonl --out <校验结果.json>
```

作者分类表来源：`infbug/bugs-in-LLM-inference-engines@ef89a1684f26d3827897a7633795a08e7b0ac02a`，MIT；索引保留其原始标签，见 [许可](THIRD_PARTY_TAXONOMY_LICENSE.txt)。此许可不代替 Issue/评论各自复用条件。SO 原文作者和逐帖许可保存在私有快照。当前公开索引不含第三方正文、答案或评论。

新流程入口为 `history`、`collect_pool`、`source_rights`、`freeze_dataset`、`experiment`、`serving`、`benchmark_service` 和 `profile_model`。服务提供候选类别、输入逐字引用和明确标为模板的检查建议，不能把它们当作已确认根因或学到的修复解释。具体命令与局限见 [RUNBOOK](RUNBOOK.md)。
