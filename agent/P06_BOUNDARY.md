# P06 传输边界返工

同一个 80 ms 慢响应故障脚本，在执行端 Windows 的整题观测由 375 ms 降到约 109 ms，脚本最终记录 time_budget_exhausted。模型请求使用单调的绝对截止时间。连接使用剩余预算，收发阶段由同一截止时间触发客户端套接字中断，即使服务持续发来少量响应头或响应体。实测整题还包含调度、图状态收尾和测量精度开销。关闭客户端等待与服务端停止生成是不同的边界，本次验证的是前者。

顶层数组、错误的 assistant 形状及错误的 token 统计返回 model_response_invalid。CLI 会保存错误轨迹和停止原因并退出 2。保留 4 MB 响应体上限。

运行提交 00475d6462919be6f88b621cecc9de308e1c8553。完整 agent/tests 在 Windows Python 3.10.9 通过 20 项。新增测试覆盖缓慢响应头、缓慢响应体、异常形状和 CLI 落盘。真实 Windows Ollama 短查询在约 18.38 秒内完成文档调用与引用并确认卸载。本轮没有运行新的 GPU 基准。旧 P06 发布轨迹保留。

- [审查端故障脚本输出及基线](p06-boundary/fault-reproduction.json)
- [修复后的真实模型短查询](p06-boundary/docs.json)
- [会话和模型卸载状态](p06-boundary/session.json)
- [发布文件清单](p06-boundary/manifest.json)
