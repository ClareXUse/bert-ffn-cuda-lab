# P32 盲评及回填验证

评审包提供问题、来源与版本范围、答案、主张与引用，以及适用的拒答证据。策略标签、评分结果、token 统计、执行轨迹和原始评测题号留在审查端。每次导出生成新的随机密钥，条目用该密钥派生编号并重新排序。评分人可以提交部分条目。审查端回填时复核原运行、结果清单、全部原始记录、评分口径和发出的评审包，再按编号将评分关联到原始记录的 SHA-256。

回填所需的密钥由审查端保管。评审包仍包含该轮问题、回答和证据，按该轮评测的私有资料处理。回答的内容或表达方式可能让评分人推测策略。审查端根据参与过程确认评审来源，工具记录来源声明。留出轮次还需要原冻结清单及与清单匹配的评分口径。

Windows 和 WSL 对两批封存的真实模型输出独立演练，汇总逐字节一致。84 道公开题共 168 份答案全部绑定回原记录，429 条引用保留。重新发包获得不同的条目编号，两批记录的错包评分和修改过的原始结果都被拒绝。Windows 和 Linux 各通过 137 项离线测试。[复算记录](p32-evidence/rehearsal.json)

留出评测候选配置记录了固定模型、预算及三种对照策略，包括 RAG、已登记证据流程和 Agent。候选配置的证据库指纹已用 Windows 和 WSL 分别重建的索引核对。审查端可用该配置准备冻结清单，按[开发题集说明](EVAL_SPLIT.md)合并 84 道公开题并筛查重合。[候选配置](p32-evidence/evaluation-config.json)

## 审查端复现

评测结果已封存后，审查端执行以下命令。`private` 为审查端控制的目录。

```bash
python -m agent.blind_review export --run private/run --rubric private/rubric.md \
  --freeze private/freeze.json --output private/blind-assignment
```

只把 `blind-assignment/share` 中的 `packet.json`、`rubric.md` 和 `grades-template.json` 交给评分人。评分人填写姓名或评审代号、引用支持、归因、完整性和依据，保留评分所对应的条目编号和原包哈希。部分提交时删除尚未评分的条目。收到评分后，审查端核实来源，再运行回填和汇总。

```bash
python -m agent.blind_review attach --run private/run --exported private/blind-assignment \
  --grades private/returned.json --origin independent_human --output private/attached.json
python -m agent.review_evaluation --run private/run --reviews private/attached.json \
  --summary-only --output private/review-summary.json
```

公开开发集可省略 `--freeze`。以下命令使用已封存的两批公开开发记录，生成各两份评审包，用脚本填表并按条目检查回填。真实模型输出、答案原文和引用关系保留，脚本评分只用于检验工具链。独立留出题与真实人工评分当前为 0。

```bash
python agent/p32-evidence/rehearse.py --output tmp/blind-review-rehearsal.json
```
