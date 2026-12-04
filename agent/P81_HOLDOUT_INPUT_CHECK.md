# 独立命题的本地格式检查

审查员可以在准备证据库前检查私有 `questions.json` 和 `labels.json`。新增命令复用正式冻结的输入模型，在一次检查中定位两份文件的错误。终端只显示结果和错误总数。私有报告记录文件类别、从 1 开始的数组记录编号、字段路径及固定错误代码。路径中的嵌套数组下标从 0 开始。能解析到位置的 JSON 语法错误还会记录行号和列号。未知字段统一显示为 `<member>`。

用同一组错误输入实测，正式预检入口退出并返回通用错误，未生成结构化报告。格式检查一次定位了四处问题，包括版本格式、额外字段、答复状态和空的复核项。测试也覆盖题目与标签 ID 不匹配、重复 ID、规范化后重复的题面和数值标签缺少分母。终端和报告中未出现注入的题面片段、私有 ID、字段名或值。

一份格式正确的标注引用了不存在的来源，格式检查通过，正式预检报 `unavailable_reference` 并阻止冻结。换回登记文档引用后，演练题完成正式预检并生成冻结承诺。Windows 和 WSL 的演练报告逐字节一致。此次演练没有生成模型答案，也没有计入独立留出题。[演练回执](p81-evidence/windows-input-audit.json)

```powershell
& $py -m agent.holdout_input_check --questions "$private/questions.json" --labels "$private/labels.json" --report "$private/input-check.json"
```

每次使用新的私有报告路径。修正结构后按发布流程做证据预检和冻结。[独立评测复现](../deliveries/profiler-agent/REPRODUCE.md#审查端独立评测)
