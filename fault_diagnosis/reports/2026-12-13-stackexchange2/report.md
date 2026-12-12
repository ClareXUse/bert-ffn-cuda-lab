# 初始正文重建、全批审阅与跨来源隔离

2026-12-13。本轮完成固定32条问答样本剩余20条的初版、修订差异、全部可见回答和评论审阅；新增5条拒答候选建议。实现离线原始响应核验、初始正文重建及跨来源隔离图。全套69项测试通过，3份重建结果和2份关系图产物逐字节复跑一致。第三轮诊断模型仍未冻结、训练或校准，本轮没有新增准确率或性能收益结论。

|口径|结果|
|---|---|
|本来源累计全文审阅|32/32；本轮20，前批12，不重复计算|
|候选建议|12：兼容1、正常1、配置6、初始文字不足4；均为助手silver建议|
|其余记录|排除14、辅助6；不自动转换为unknown标签|
|初版重建|32条均取得唯一API修订1，时间匹配且早于首个回答；仍需保留平台合并编辑限制|
|合并隔离图|737事件/631组；隔离36/31组、仅开发84/29组、暂未发现旧暴露617/571组|
|旧池保留|705事件/600组，全部旧状态和旧家族不变；73已知类/22拒答候选计数不变|
|新来源关系|32事件/31组；两条CUDA机制问答同组，没有显式链接连接旧事件|
|文本扫描|12候选初版与735个有非空正文事件、822份正文版本比较；5词Jaccard≥0.08配对为0|
|核验|20份新增全文回执、12条支持片段、12份初版输入哈希、69项测试；网络关闭回放|

重建器首先根据固定选样和原始HTTP响应重组问题、回答、修订、评论，核对快照中的全部文本和完整性字段。只允许从API修订1取正文及当时标题，不从当前正文或答案补缺字段。输出缺省不批准训练。已测试缺失历史、重复初版、错误时间、外来修订、答案先于初版、篡改正文/评论/修订和离线缓存缺失；缓存缺失直接失败，不隐式联网。全部32条重建成功不等于32条都适合作评测，API可能合并连续编辑的限制仍存在。

本轮新增候选中，#75426868初版缺TensorFlow版本、GPU枚举和完整加载日志，TensorRT加载警告不能单独确定GPU不可用原因；#60798910初版缺数据路径及加载代码，后补正文与自答才揭示Drive读取瓶颈；#58756919初版缺共存TensorFlow会话、buffer和上下文初始化次序，后续allow_growth处理及原作者的内存冲突推测不能回填。这3条只作为初始文字条件下证据不足的候选，后续诊断建议与确定根因分开。

#54622842初始错误来自CuPy数组索引Python列表，报告者确认调用方式调整后错误消失，但后续速度和旋转NMS需求没有完成；#58581464原作者确认普通列表中的嵌入模块未注册，model.cuda没有迁移这些权重。两条均作为调用方配置/API用法候选，不当作引擎缺陷。#48347728虽然有采纳自答，但同时修改优化器与学习率，随后溢出/除零解释缺证据，因此只作辅助；#41182155的加速报告同时改变尺寸、计时和运算方式，也不作为确定性能根因。物理坏卡、TPU故障、热方程、通用CUDA/图像处理示例等依任务范围排除，不靠关键词扩大主线数据量。

跨来源图保留所有历史家族，传播组内最严格暴露状态；扫描所有已收集问题正文版本、回答和评论中的GitHub issue/PR/commit及Stack Overflow问题/答案链接。48个回答别名映射回问题，commit短前缀保守关联；排除和辅助记录也参与。#43659314与#62332379因机制引用同组。旧历史测试、跨引擎、校准暴露没有重置，图在反向输入顺序下相同。链接和文本阈值只能提供保守隔离证据，不能证明根因相同或完成全部语义、设备和模板去重。

12条候选统一绑定API初版；前批7条中2条因渲染差异改变字节哈希，已验证语义标记等价并保留旧哈希及迁移记录，不增加全文审阅计数。本轮补充第三轮协议中的历史重建和跨来源传播规则，发生在任何第三轮诊断模型运行之前。模型输入仍只有初版正文，讨论仅供标签审阅和隔离。

12条候选的初版及支持帖许可字段均为CC BY-SA 4.0，作者、原链接、修订GUID和修改说明保存本地。已阅读[站点逐修订许可说明](https://stackoverflow.com/help/licensing)与[CC BY-SA 4.0完整条款](https://creativecommons.org/licenses/by-sa/4.0/legalcode.en)，记录署名、修改标记及分享改编内容的许可要求；字段核验不等于全部下游模型使用权利已完成审查。整批还有其他版本内容，未用当前许可覆盖历史。原文、支持短引、作者记录及模型仍不进入仓库。

从公开代码仓库根目录执行，所有输出必须使用新目录：

```powershell
python -m fault_diagnosis.stackexchange_history --source E:/fault-diagnosis-runs/2026-12-13-stackexchange/intake-verification --out <新的重建目录>
python -m fault_diagnosis.cross_source_graph --github-snapshots E:/fault-diagnosis-runs/2026-12-12/inference-pool-v1/snapshots.jsonl --github-snapshots E:/fault-diagnosis-runs/2026-12-13-data-expansion/external/snapshots.jsonl --threads E:/fault-diagnosis-runs/2026-12-13-stackexchange/intake-verification --prior E:/fault-diagnosis-runs/2026-12-13-triage3/audit/exposure_graph.json --out <新的关系图目录>
python fault_diagnosis/reports/2026-12-13-stackexchange2/near_duplicate_scan.py --source E:/fault-diagnosis-runs/2026-12-13-stackexchange2 --out <新的文本扫描文件>
python -m unittest discover -s fault_diagnosis/tests -v
```

本地证据在`E:/fault-diagnosis-runs/2026-12-13-stackexchange2`；前批原始响应保持不变。`candidate_index.json`绑定12条建议的输入、组和暴露状态，尚非冻结训练清单。`graph_evidence.json`保存关系依据与源文件大小/哈希；本批源代码、测试、协议和报告哈希见artifact_manifest。`verification.json`核验本轮20条新增审阅回执，`complete_review_summary.json`记录包含前批12条在内的32条最终计数。

下一步沿旧映射队列索引78继续79条，并扩充新的独立来源候选；本批32条已无未读线程。GitHub全文279条与问答全文32条按来源分别报告，不相加为独立事故数。第三轮所需校准/最终测试组数、数据规模、跨来源独立验证、强基线、学习曲线与专家一致性尚未完成，目标继续active。
