# 按已核验的文档段落修正引用

对范围与版本明确的官方文档问题，候选版把模型声明中的事实与已检索段落逐条核对。声明事实与问题匹配、原引用无法支持声明时，系统用已有的合格段落修正引用。修复记录指向原模型声明，复算时重核事实、版本、来源哈希和引用段落。

固定 Qwen3 32B 用同一道定向问题在 Windows 重测。首次查询仍由测试注入超时，两版均执行三次工具调用。旧版在扩检后反复使用无关的 E1，最终到达 `claim_verification_failed`。候选版使用通过核验的 E2，保留原声明 `profiler_activity_selection` 并完成回答。模型调用由 5 次降至 3 次。这两条原始轨迹的耗时分别为 14.66 秒和 11.33 秒，每版各一次，供排查调用链。[旧版真实模型轨迹](p132-evidence/live-model-expanded.json) · [候选真实模型轨迹](p133-evidence/live-model-windows.json) · [引用逐项复算](p133-evidence/live-citation-audit.json)

| 使用冻结模型回复和登记文档回执复测 | Windows 与 WSL 结果 |
| --- | --- |
| 扩检取得支持段落 | 保留事实，改用 E2。 |
| 问题已注明官方文档和版本，调用方省略来源字段 | 保留事实，改用 E2。 |
| 支持段落已在当前检索结果中 | 两次工具调用即可完成，无需扩检。 |
| 询问两项文档事实，其中一项已引用正确 | 一项修复为 E2，另一项保留 E3。 |
| 指定只能引用 E1、与另一版本冲突、或检索结果缺少支持 | 三项都停止于声明核验失败。 |

两平台的七项对照与 HTTP/SSE 用例均通过，五种更改声明位置或引用范围的记录均被离线核验拒绝。文档检索和复算使用固定 PyTorch 快照。新增 GPU 性能采样和独立盲评均为 0。[Windows 对照](p133-evidence/after-windows.json) · [WSL 对照](p133-evidence/after-wsl.json)

```powershell
python agent/p133-evidence/probe.py --root tmp/release-data --service --output tmp/document-citation-repair.json
python agent/p132-evidence/live_probe.py --root tmp/release-data --expand --output tmp/live-model-recovered.json --citation-audit tmp/live-citation-audit.json
```
