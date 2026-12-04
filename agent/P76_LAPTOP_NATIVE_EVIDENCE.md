# 登记 RTX 4070 Laptop 早期原生基线

把早期 RTX 4070 Laptop WSL 发布纳入证据库，共增加 27 条登记运行和 2,500 条历史计时采样。注册过程固定 13 个原始或汇总文件的哈希，并校验计时代码与采样元数据记录的提交、脚本哈希、设备和环境。计时从原始 CSV 复算，CUDA Event 与同步墙钟分开提供。[早期发布](../reports/4070-local-validation/REPORT.md) · [登记文件清单](laptop-native-pins.json)

| 历史材料 | 登记运行 | 采样及使用范围 |
| --- | ---: | --- |
| FP16 eager | 12 | 1,200 条，按形状与轮次回答两种计时 |
| FP32 eager | 12 | 1,200 条，保留 B8/S512 编码器异常轮的原始 50 条记录，排除该轮的计时结论 |
| B8/S512 FP32 时钟复测 | 1 | 100 条，独立进程、独立运行 ID，与原 FP32 共用留出分组 |
| FP32 编码器和 FFN Trace | 2 | 固定发布摘要与原始 Trace 哈希，只提供受支持的 kernel 事件数和累计时间 |

原始 FP32 异常轮的 50 条样本中，GPU Event 均超过同步墙钟 0.1 ms 以上。原因仍未确定。针对该轮的计时请求返回证据不足，附原运行及排除轮次的回执。复测的 100 条样本没有重现这一条件，运行 ID、源码版本与原采样分别保存。

Windows 以真实 HTTP 工具回执核对正常轮次、原始异常标记、显式复测、跨设备比较限制和 Trace 字段。问答边界另用合成回执验证，留出题由审查端独立撰写。早期 RTX 4070 Laptop 编码器 Trace 与 RTX 3090 WSL 记录同为 639 个 kernel 事件，原始 Trace 哈希与 kernel 累计时间各自独立。早期发布只提供摘要，区间并集留作缺证。复现使用历史记录，未新增 GPU 采样。[验证回执](p76-evidence/windows-laptop-native.json)

可用于独立命题的目录由 46 条登记运行、四个证据组增至 73 条、七个证据组。新增的分组为 FP16、FP32 与 Trace。公开开发包仍为 120 道题，正式留出题和独立人工评分另行验收。[命题目录规则](P75_HOLDOUT_INVENTORY.md)

```powershell
python -m agent.laptop_native_probe --root <prepared-evidence> --output tmp/laptop-native.json
```
