# Trace 问法与回答字段核对

同一批 15 道中英文开发对照，在固定 Qwen3 32B 上由 2 道通过增加到 15 道通过。对照要求返回的字段、单位、取值、状态、引用和缺证回执全部匹配。两版读取的 `summarize_trace` 回执摘要一致。[逐题结果](p63-evidence/windows-receipts.zip)

| 模型后端 | 修正前通过 | 修正后通过 | 修正前后生成次数 |
| --- | ---: | ---: | ---: |
| 固定 Qwen3 32B Q4_K_M | 2/15 | 15/15 | 15 → 12 |
| 本地模型替身 | 2/15 | 15/15 | 15 → 12 |

旧版可以找到指定 Trace，但 `record`、`show` 等问法会走完整摘要。新版在请求位置识别这些英语输出动词和中文的“记录”“返回”“显示”。单项请求只输出对应指标，明确排除的指标不计入回答。名词用法、定义问法、能力探问和否定句纳入识别回归，宽泛的摘要请求仍输出登记的四项指标。

两道混合题只返回登记的 639 个 kernel 事件，SM 占用率用同一份已核验回执说明缺证。单独请求 SM 占用率时返回证据不足。三道题均无需模型生成。回答引用核对生成该结论所需的三个源文件，工具回执保留四个源文件及完整数据。

在 Windows 上通过实际 HTTP/SSE 服务运行两版。问题、登记 Trace、模型摘要和模型设置相同。测试附带用于本地替身的 `Probe model-first.` 标记。另核对 208 项回归以及 P44、P46 的历史评分结果。正式独立留出和人工评分另行验收。

```powershell
python -m agent.trace_wording_probe --root <prepared-evidence> --output tmp/trace-wording.json
python -m agent.trace_wording_probe --root <prepared-evidence> --output tmp/trace-wording-live.json --with-model
```

指定旧检出可加 `--workdir <baseline-checkout> --observe`，保存未通过的逐题结果。Linux CI 在重建的证据上运行模型替身版本，上传完整回执。[证据索引](p63-evidence/artifact-manifest.json)
