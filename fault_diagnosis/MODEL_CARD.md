# 本地故障分类适配器

本卡对应首轮小样本实验，不是推荐部署的通用诊断模型。底座为 [Qwen2.5-3B-Instruct 固定修订](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct/tree/aa8e72537993ba99e69dfaafa59ed015b17504d1)，3,085,938,688 个参数。原始权重 BF16，本轮统一 FP16 运行；不执行远程模型代码。

本地保存两个 LoRA adapter，学习率分别 1e-4 和 5e-5，其余配置相同：rank 16、alpha 32、dropout 0.05、q/k/v/o 投影、7,372,800 个可训练参数、seed 42、microbatch 1、累积 8、一个 epoch。训练集 18 条、15 个独立问题组，只有 3 次有效更新。FP32 adapter/优化器配合 FP16 底座和 autocast，目标 token 之外全部 loss mask=-100。adapter 重载已用于实际评测。

输入为诊断时的初始 Issue 正文，输出严格 JSON `{"category":"compatibility|implementation|unknown"}`。两类是原作者根因标签的合并候选，不能视为已确认根因。训练没有解释或修复真值；运行时引用由确定性选择器从模型可见的输入片段中提取，检查建议来自静态模板。

开发集上两次 LoRA 的 macro-F1 均为 0.286，低于同证据基础模型 0.583。固定选定的 1e-4 adapter 在 test/cross_engine 为 0.800/0.697，基础模型为 0.286/0.583，但样本仅 5/10 条，不能称稳定收益。保留预先按开发集选出的原序基础模型作为服务研究参考；不根据后验测试改选。全部方法与拒答情况见 [适配报告](reports/2026-12-12-adaptation/adaptation_report.md)。

适用范围仅限本地、人工核对的研究演示。未评估分布外拒答、真实线上日志、多轮诊断、自动修复、其他语言、全 28 类多标签或多 GPU。助手复核存在标签错误风险；公开案例可能被基础模型预训练见过。没有自动执行建议的功能。

底座适用 [Qwen Research License](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct/blob/aa8e72537993ba99e69dfaafa59ed015b17504d1/LICENSE)，不能默认 Apache-2.0。原始贡献复用记录、作者表格 MIT 许可和各历史仓库许可单列保存。本仓库不包含底座权重、训练正文或 adapter；本地 checkpoint 哈希在报告附件中登记。
