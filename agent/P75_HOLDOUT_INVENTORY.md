# 独立命题的登记证据清单

发布预检现在对每条登记运行应用实验族与物理分片的隔离规则，再生成审查端的候选清单。旧预检把 47 个未被开发题直接引用的实验族都列为可选。逐条应用冻结规则后，其中 21 个实验族必须排除，因为它们和开发题共用已使用的 FP32 原始 CSV。新清单留下 26 个实验族的 46 条运行，归入以下四个证据组。

| 命题证据组 | 登记运行 | 可核对内容 |
| --- | ---: | --- |
| RTX 3090 Windows FP16 | 12 | 原生 eager 计时，按输入形状、轮次和两种计时口径取数 |
| RTX 3090 WSL FP16 | 12 | 原生 eager 计时，按输入形状、轮次和两种计时口径取数 |
| RTX 4070 Laptop 第二轮，完整编码器 | 11 | 特定配置的计时、Trace 和精度记录，保留原诊断限制 |
| RTX 4070 Laptop 第二轮，单层 FFN | 11 | 特定配置的计时、Trace 和精度记录，保留原诊断限制 |

预检的 `holdout_evidence_coverage.authoring_groups` 提供候选运行 ID 和模式。四个类型化文档事实均已进入公开开发题。同一证据组可支持多个题面，题量增长也要结合证据组覆盖解释。命题时仍须独立核对跨语言近重复、归因和引文语义。

标签仅在 `retrieval_ids` 声明登记实验时，同样参与冻结隔离。用当前 120 道开发题对 140 条登记运行逐条构造隔离测试，冻结规则接受 46 条并拦截 94 条，与目录一致。测试输入仅用于检查门槛，独立命题还由审查端管理。[Windows 审计回执](p75-evidence/windows-holdout-inventory.json)

```powershell
python -m agent.audit_holdout_inventory --root <prepared-evidence> --prepared <release-preflight> --output tmp/holdout-inventory-audit.json
```
