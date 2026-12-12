# GPU 故障诊断实验

当前交付是 D0/D1：数据采集、审计工具和首批 100 条初审。**尚未获得训练批准，未运行模型训练或性能评测。** 100 条不等于 100 条已验收：28 条核对了当前正文和全部已取讨论文本，72 条只看了标题及片段；全部尚缺初始正文与复用条件核验。

参见 [设计](DESIGN.md)、[数据卡](dataset_card.md)、[复核指南](labeling_guide.md) 和 [实测记录](reports/2026-12-12/data_audit.md)。代码运行在独立 Python 3.10 环境，不需要 GPU；原始响应放仓库外，公开目录只有索引和汇总。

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

后续先补全文与历史版本核验，收窄可由输入支持的任务，冻结关联组及类别，再运行规则/TF-IDF 和未微调 3B 对照。Qwen 元数据可用 `python -m fault_diagnosis.capture_metadata --out <新元数据目录>` 获取；它不下载权重。LoRA、服务和 GPU 性能实验均未启动。
