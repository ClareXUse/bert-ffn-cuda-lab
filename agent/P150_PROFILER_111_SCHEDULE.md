# PyTorch 1.11.0 的采集窗口与诊断边界

PyTorch Issue #83835 的报告者使用 PyTorch 1.11.0 和 ROCm，描述了训练步骤和 GPU kernel 在 Trace 中看起来提前结束的现象。候选版可加载锁定在 PyTorch v1.11.0 发布提交的 Profiler 与 Autograd 源码。沿用帖子中的 `wait=1`、`warmup=1`、`active=1`，程序按首次循环推算第 2 步进入活动区间，进入第 3 步时结束这一周期。步骤从 0 编号。源码还显示，Autograd Profiler 的退出路径在 `use_cuda` 为真时先同步，再关闭采集。报告里的 ROCm 构建在出错时实际执行了什么，仍需用原始 Trace 和运行配置核对。[原始报告](https://github.com/pytorch/pytorch/issues/83835) · [调度和步进源码](https://github.com/pytorch/pytorch/blob/bc2c6edaf163b1a1330e37a6e34caf8c553e4755/torch/profiler/profiler.py#L196-L225) · [Autograd 退出源码](https://github.com/pytorch/pytorch/blob/bc2c6edaf163b1a1330e37a6e34caf8c553e4755/torch/autograd/profiler.py#L197-L209)

| 对照 | 实际结果 |
| --- | --- |
| 默认资料库，原问题 | 按 1.11.0 查找一次，保存缺证回执。 |
| 加载 1.11.0 源码，原问题 | 两次检索核对六处源码引用并给出部分回答。首轮活动步骤为 2，下一步为 3。 |
| 中文变体，`wait=0`、`warmup=1`、`active=3`、`skip_first=2`、`repeat=1` | 活动步骤为 3–5，下一步为 6。 |

两个窗口均与固定上游源码的调度函数运行结果一致。HTTP/SSE 复测走真实服务，模型端点不可用时也完成了原问题。另验证一条查询预算的终态、四项回执篡改、源码哈希篡改和普通检索一致性。此次只运行了源码中的调度函数，GPU 采样为 0。默认审查仍使用 156 道公开开发题，版本扩展对照随本报告提供。[复算摘要](p150-evidence/audit.json)

```powershell
python -m agent.prepare_demo --docs-via-curl --with-profiler-1-11 --output tmp/release-data-profiler-111
python agent/p150-evidence/probe.py --base tmp/release-data --expanded tmp/release-data-profiler-111 --http --output tmp/profiler-111-audit.json
```
