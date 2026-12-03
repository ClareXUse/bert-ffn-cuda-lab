# 独立留出评测的离线命题页

解压后用浏览器打开 `AUTHORING.html`。资料包内置 7 组登记证据、73 条运行和 6 条 PyTorch 2.7 文档事实。选择保留轮次的计时或 Trace 指标时，页面把精确数值、计量单位及来源 ID 写入对应标注。排除的计时轮次单独显示。选择文档事实时，页面写入固定文档版本和证据 ID。需要补充归因限制、缺失字段或其他标注时，可展开完整 JSON 编辑。[下载资料包](p116-evidence/holdout-authoring.zip)

草稿由命题者显式保存和载入。页面通过本地文件打开，证据、模板和脚本均内置。完成后导出两个 JSON 文件，交由审查者运行正式格式检查、拆分和证据预检。[正式预检说明](../deliveries/profiler-agent/REPRODUCE.md#审查端独立评测)

本轮用禁用网络的 Windows Chrome 和 Edge 演练了两道题。GPU Event P95 和官方文档标注均通过 Python 预检并生成演练冻结文件。无效 JSON 被浏览器拦截，私有草稿经本地文件保存后可恢复。1366 和 390 像素宽的页面均无横向溢出或外部资源请求。改动 HTML 后即使重算包内清单，检验仍会拒绝。正式独立题、模型生成和 GPU 新采样均为 0。[演练记录](p116-evidence/browser-audit.json)

包的 SHA-256 为 `f2f706c64b6e29c5932edad04b22f620302ba9dc753b3e84d1d8d4a0ed986637`。使用此提交的仓库和锁定依赖。`--inspect` 核对独立公布的哈希、包内清单、回执指纹和页面与包内数据的一致性。`--verify` 使用登记证据完整重建并逐字节比对。

```powershell
& $py -m agent.holdout_authoring --inspect agent/p116-evidence/holdout-authoring.zip --sha256 f2f706c64b6e29c5932edad04b22f620302ba9dc753b3e84d1d8d4a0ed986637
```
