# P06 开发轨迹与 P11 留出集

runtime_smokes.json 和 M1 的 dev_retrieval.json 都是开发集。只读索引的来源白名单排除题目、参考答案和这些轨迹。P06 的日志只用于验证工具循环、限制和故障处理。

P11 进入评测前，由独立审查端标注和保管留出题，先按题型、实验族和近重复划分，再记录题目与规则的 SHA256 以及冻结时间。模型版本、提示词、检索配置、预算和评分规则随评测提交锁定。开发端在交付固定配置之前保持留出题和答案不可见。现阶段独立留出集仍待标注和冻结。

审查端可使用 `python -m agent.eval_freeze freeze`，传入 `--dev-questions`、`--dev-labels`、`--holdout-questions`、`--holdout-labels`、`--config`、`--rubric` 和 `--manifest`。同一命令将 `freeze` 换成 `verify` 即可核验。题目和标签为 JSON 数组，使用相同 ID。每道题填写 template 和 document 或 experiment 的泄漏分组，标注记录应回答还是拒答、可接受的来源 ID 和独立人工检查项。评审模板见[冻结评测口径](eval/RUBRIC.md)。
