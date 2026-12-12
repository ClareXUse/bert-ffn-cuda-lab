# 本地故障分类适配器

2026-12-13 更新至第二轮，适用范围为人工核对的本地研究演示。底座固定 Qwen2.5-3B-Instruct@aa8e72537993ba99e69dfaafa59ed015b17504d1，3,085,938,688 参数；FP16 运行，不执行远程代码。完整比较见 [第二轮报告](reports/2026-12-13-iteration2/report.md)，[首轮报告](reports/2026-12-12-adaptation/adaptation_report.md) 保留历史结果。

按登记的开发选择规则锁定 LoRA 1e-4、3 epoch、seed 42，r=16、alpha=32、dropout=0.05，q/k/v/o，7,372,800 可训练参数。train 27 条/21 组，microbatch 1、累积8，12次更新；目标token之外loss mask=-100。另一个seed开发复测已运行，不用最终测试选择seed。全部四组和复测adapter仅存本地，保留文件哈希。

开发macro-F1 0.750，seed43为0.733；新test 3条为1.000，新TensorRT-LLM 8条为0.733。原序底座为0.667/1.000/0.333。选型后补充的相同证据输入底座在开发集也是0.750，不能称开发集已证明微调独有收益；跨引擎差值组bootstrap区间包含0。新测试组与旧测试全家族隔离，但属于助手复核的本地冻结评测，不是专家盲测。

输入仅为未经编辑的初始Issue正文，输出JSON候选类别compatibility/implementation/unknown。未训练解释或修复真值；引用由确定性选择器从模型可见片段抽取，建议检查项为静态模板，不是学得的修复解释。短标签检索对照不属于该adapter，候选logits不是校准置信度。

LoRA可在加载时合并：35条训练/开发贪心输出逐字一致，实际服务8条开发输出和引用核对通过。FP16合并有舍入差异，有限案例一致不等于全输入数值等价。服务只监听loopback，GPU单worker，具备有界队列、协作取消、超时与背压；实测和独立Nsight见报告，不宣称生产SLA。

旧探索性检查的5条输入均未输出unknown，没有参与调参。[后续复查](reports/2026-12-13-triage/legacy_reassessment.json)发现其中llama.cpp #9727仅有安装错误怀疑、无修复确认，因此不能把这5条统称为已确认正常/配置，也不能把0/5当作可靠拒答错误率。原始预测保留，所有已暴露案例继续隔离。没有真实生产日志、多轮诊断、自动修复、完整28类多标签或多GPU验证。助手标签可能错误，公开案例可能已被底座预训练见过。当前研究结果不支持无人监督自动诊断上线。

底座遵循Qwen Research License，不能默认Apache-2.0。原始Issue贡献历史许可、作者分类表MIT许可分别登记。公开仓库不包含底座、训练正文或adapter；checkpoint manifest仅记录本地文件哈希与大小。
