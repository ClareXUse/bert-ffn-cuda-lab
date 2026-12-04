# PyTorch Profiler 的步进、回调与逐周期导出

PyTorch Issue #83835 报告了一个 PyTorch 1.11.0 / ROCm 的 ResNet50 训练 Trace 看起来没有覆盖整步的问题。现有资料库缺少该版本的官方文档，原版和候选版均保存了指定版本的缺证回执。此次没有重跑原训练或确认截断原因。另以两道 PyTorch 2.7 使用题验证相关 API 行为。[原始报告](https://github.com/pytorch/pytorch/issues/83835)

| 公开开发题 | 原版 | 候选版 |
| --- | --- | --- |
| 原始 1.11.0 / ROCm Trace 的截断原因 | 按指定版本查找后返回缺证 | 保留同样的缺证结论 |
| 调度何时触发回调，以及如何通知进入下一步 | 取到了相关段落，仍缺可核对结论 | 分别核对 `RECORD_AND_SAVE` 对应的回调和 `profiler.step()` 的步进信号 |
| Kineto 的一次导出范围，以及如何保存各周期 | 引用了最后一个周期，遗漏逐周期保存办法，并附无关假设 | 核对最后一个周期的限制和在回调内按周期写独立文件的方法 |

模型用同一版本 Qwen3 32B 各跑三题。通过整题证据门槛的题数从 1 增至 3。回调题的首次搜索缺少两个准确段落，候选版按模型提交的待核验结论各补查一次，再从登记回执核对引用。导出题由模型发起搜索，一次取得两个相关段落，程序核验后直接生成答复。两道 2.7 题分别保存三份和一份工具回执。[步进接口](https://docs.pytorch.org/docs/2.7/profiler.html#torch.profiler.profile.step) · [回调参数与示例](https://docs.pytorch.org/docs/2.7/profiler.html#torch.profiler.profile) · [导出接口](https://docs.pytorch.org/docs/2.7/profiler.html#torch.profiler._KinetoProfile.export_chrome_trace)

实测另核对了两个 HTTP/SSE 请求、四种回执篡改和两次工具调用预算下的终态。用已核对的文档快照从空目录重建索引，重新核验 14 个登记文档段落。原始模型轨迹与三个案例已进入公开开发包，相关证据从独立命题候选中排除。预检包含 156 道公开开发题。本轮无新增 GPU 采样或独立评分。[逐题复算](p149-evidence/audit.json) · [实测轨迹与题目](p149-evidence/)

```powershell
python agent/p149-evidence/audit.py --root tmp/release-data --http --output tmp/profiler-cycle-audit.json
```
