# 离线证据页

审查预览现在导出单文件 `PREVIEW.html`。页面显示计时对照、诊断结论及评测范围。每个场景可展开原问题、引用、工具与 SSE 事件以及完整 JSON 回执。计时图使用 GPU Event，按各独立进程的 P50 取中位数，并注明相对变化的分母。[HTML 示例](../../agent/p60-evidence/PREVIEW.html)

生成时核对预检配置、比较工具登记摘要和每份回执的 SHA256，从轨迹重算调用数，复核事件顺序与终态。测试中改动回执或将路径指向预览目录外，均无法生成页面。页面内嵌样式和数据，可在断网时打开。点击官方文档或源码来源时仍需相应网站的访问权限。[生成实现](../../agent/preview_report.py)

Chrome 在断网状态下以 1366 像素桌面视口和 390 像素手机视口实测。场景导航、键盘展开和原始回执检查均通过，展开后页面宽度无溢出。Windows 和 WSL 从同一批封存回执生成字节一致的 HTML。两个平台各通过 202 项测试。示例来自三道公开场景，独立留出和人工评分仍为零。[浏览器与平台核验](../../agent/p60-evidence/verification.json)

```powershell
python -m agent.preview_report --preview agent/p59-evidence/examples --output tmp/profiler-evidence.html
```
