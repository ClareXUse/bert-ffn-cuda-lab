# 候选 Agent 的证据门槛

50 家公司岗位分析中，42 家要求评测或基准能力。项目原先的发布审计验证留出题规模和盲评共识覆盖，允许发布包含失败的完整评测。现在单独给候选 Agent 判断证据是否达标。报告保留原评分和原始回执，并按题目应完整回答、部分回答或拒答分别计算配对结果，便于发现某一类请求的退化。[岗位来源及能力统计](https://github.com/ClareXUse/bert-ffn-home-bridge/blob/main/tasks/profiler-agent/market/ANALYSIS.md)

自动检查从封存的逐题答案与冻结标签核对越出证据范围的引用，以及预期应拒答却输出答案或引用的情况。盲评检查两位独立人工在引用支持或归因上达成一致的失败。已核对的关键失败会阻止候选达标。完整性、数值、单位与分母仍进入逐题评分，缺项和运行故障仍计入失败分母。关键违规计数按类型各自统计，同一份答案可以触发多项。公开汇总只包含计数，留出题和评审明细由审查端保管。

## 公开开发对照

用同一批公开题重放 P79 已封存的 Qwen3 32B 输出，重新核对 6 题、5 种策略的 30 份原始结果。默认 Agent 与关闭代码检索的版本在 5 道完整回答题上分别通过 5 道和 2 道，三个配对差异都在这一类题。唯一一道拒答题，两种策略均通过。30 份答案未命中本轮自动关键违规规则。这批数据来自开发题，独立命题与人工评审数均为 0。[原始对照](p79-evidence/study) · [机器可读汇总](p100-evidence/public-quality.json)

```bash
python agent/p100-evidence/replay.py --output tmp/p100-public-quality.json
python -m unittest agent.tests.test_release_evaluation agent.tests.test_review_evaluation
```

在 40 题、120 份结果的封存测试夹具中，双人盲评齐全时能发布评测报告。候选被判定存在不支持主张的引用、无依据归因或缺证时强答，候选门槛失败，已有对照仍可复算。留出验收使用 `--require-candidate-ready`，完整步骤见复现手册。[复现说明](../deliveries/profiler-agent/REPRODUCE.md)
