# GPU 故障诊断实验

2026-12-13 最新：[原类别证据补核与队列续批](reports/2026-12-13-mapped/report.md)。GitHub全文295条，76已知/25拒答候选；新增58对比较和1条保守隔离边，737事件/630组。原类别候选也逐条核验支持，补齐1条历史许可范围；71项测试、7份审计及跨来源图复跑通过。第三轮未冻结、训练或校准，旧映射尚余63条。

2026-12-13 前批：[初版重建与跨来源隔离](reports/2026-12-13-stackexchange2/report.md)。32条问答已全部全文审阅，单列12条候选建议；原池73已知/22拒答不变。737事件隔离图保留所有旧暴露，69项测试通过，3份重建及2份图产物逐字节复跑一致。第三轮仍未冻结、训练或校准。

2026-12-13 前批：[跨来源问答与GPU机制验证](reports/2026-12-13-stackexchange/report.md)。固定采集32个问答线程，全文审阅12条、形成7条待整合建议；原池73条已知类/22条拒答不变。56项测试与离线回放通过，RTX 3090上验证最小TorchScript设备机制；不当作原模型复现或诊断效果提升。第三轮仍未训练或校准。

2026-12-13 前批：[配置/API队列完成](reports/2026-12-13-triage3/report.md)。新增6条全文审阅，累计279条；已知类候选73条、拒答候选22条。74条配置/API队列已审完，旧映射队列仍有79条。6份审计逐字节复跑一致，第三轮仍未冻结、训练或校准。

2026-12-13 前批：[配置与实现边界续批](reports/2026-12-13-triage2/report.md)。新增8条全文审查，累计273条；已知类候选73条、拒答候选20条。新增候选扫描无阈值匹配，6份审计逐字节复跑一致、旧隔离图不变。配置/API队列从68继续，第三轮未冻结、训练或校准。

2026-12-13 前批：[关系复核与候选续批](reports/2026-12-13-relations2/report.md)。补完21对关系比较，累计52对，原隔离图不变；新增6条全文审阅，累计265条，已知类候选70条、拒答候选19条。6份审计输出逐字节复跑一致，第三轮仍未训练或校准。配置/API队列从60继续，剩14条。

2026-12-13 前批：[拒答扩充与旧检查修正](reports/2026-12-13-triage/report.md)。累计259条全文审查、69条已知类候选及18条拒答候选；6份审计输出复跑一致，新文本相似关系尚余21对待审，第三轮未冻结或训练。复查发现旧5条拒答检查至少一条参考未确认：保留“5条均未输出unknown”的实际观察，撤回将其统称已确认正常/配置及可靠错误率的解释。

2026-12-13 接续复核：[近重复关系与标签修订](reports/2026-12-13-dedup/report.md)。完成27对关系比较，新增7条保守隔离边；新增12条全文审查，累计239条。已知类候选69条（含3条单独记录的silver类别修订），拒答候选11条，均未新冻结。全套48项测试通过，第三轮模型仍未运行，继续扩充独立数据。

2026-12-13 数据继续扩充：[拒答数据与暴露隔离报告](reports/2026-12-13-data-expansion/report.md)。本轮新增45条全文审查，累计227条；9条拒答候选经过正文历史及支持证据核验，其中1条只能用于开发，另外8条仍待近重复与新划分审查。705个候选事件已重新传播两轮历史暴露关系。全套43项测试通过；第三轮模型尚未运行，继续按协议扩充独立数据。

2026-12-13 第三轮进行中：[公开方法复现与拒答评测](reports/2026-12-13-iteration3/report.md)。GPUAlert原版离线实验已实际复现，473/474正确；模板重复、来源和类别口径限制已单独审计。新增风险—覆盖率与独立校准工具，全套31项测试通过。全文复核累计182条；第三轮模型尚未运行，完整目标仍在推进。见 [持续进度](GOAL_PROGRESS.md) 与 [第三轮协议](ITERATION_3_PROTOCOL.md)。

2026-12-13 第二轮：[完整结果与复现附件](reports/2026-12-13-iteration2/report.md)。累计复核 177 条，合格 63 条；隔离旧测试关联记录后冻结 46 条/40 组。四组 LoRA、额外种子、检索/短标签对照及新独立组测试已完成。所选 LoRA 跨引擎 macro-F1 0.733，底座 0.333，但只有 8 组、重采样差值区间包含 0。同证据底座开发集与 LoRA 打平，不能把开发提升全归于微调。

已核对 LoRA 合并前后 35 条逐字输出、8 条实际服务输出和引用，并完成多轮 HTTP 回放与 Nsight；可靠拒答尚未验证，旧探索性检查的参考标签限制见上方修正。详见 [第二轮协议](ITERATION_2_PROTOCOL.md) 和 [模型卡](MODEL_CARD.md)。以下保留首轮历史概况。

截至 2026-12-13，首轮小样本研究闭环已完成：673 条推理引擎候选的历史核验、108 条全文复核，冻结 38 条两类候选原因数据；训练/开发/测试/跨引擎分别为 18/5/5/10 条，按 35 个问题组隔离，TensorRT-LLM 整体留出。规则、TF-IDF、未微调 3B 原序/证据输入、两次 LoRA 训练及冻结评测均已运行。

LoRA 在开发集退化，在 5 条测试和 10 条跨引擎案例上又优于底座，尚未证明稳定收益；服务沿用测试前选出的原序基础模型。RTX 3090 上已完成流式 HTTP 回放、取消/超时/背压检查和真实 Nsight CUDA trace。小批处理通过 23 条输出一致性检查，但本轮混合长度负载没有提速，默认仍逐请求执行。原始采样及失败尝试均保留，不把研究原型当作生产诊断系统。

首批 100 条 D0/D1 初审是历史快照：当时 28 条全文、72 条片段、0 条可训练，不与后续 38 条混称。新一轮只使用未经编辑的初始正文；保留作者标签及逐条支持，助手复核不是独立专家验收。小样本二分类不代表完整 28 类根因任务。

参见 [适配结果](reports/2026-12-12-adaptation/adaptation_report.md)、[服务与 GPU 分析](reports/2026-12-12-adaptation/serving_profile_report.md)、[模型卡](MODEL_CARD.md)、[冻结协议](EXPERIMENT_PROTOCOL.md)、[运行说明](RUNBOOK.md)、[首轮索引与结果](reports/2026-12-12-adaptation/)、[历史数据卡](dataset_card.md) 和 [历史初审](reports/2026-12-12/data_audit.md)。原始响应、权重和 adapter 放仓库外，公开目录只有代码、索引和汇总。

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
