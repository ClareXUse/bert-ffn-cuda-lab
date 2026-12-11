# 第三周 Bias+ReLU 图改写与 FP8 误差比较

2026-12-08 完成图改写 Pass 和四种形状的同输入数值对照。导师提供的四张图只有单消费者图融合一次，另外三张保持原结构。原配验证器确认 12 组可见输出一致。四种形状的误差对照中，单独 FP8 的 RMSE 最低；置零与组合策略的输出零值比例相同，组合策略的 RMSE 更高。

## 图改写

按拓扑顺序记录生产节点，统计每个中间值的使用次数。只有 Add 的结果由同一条 ReLU 独占、且不属于图的可见输出时，才用同名 BiasRelu 取代 ReLU 并移除该 Add。输入顺序与可见输出列表保持一致。

| 图 | 融合次数 | 判定 |
| --- | ---: | --- |
| single | 1 | Add 的中间结果仅供后续 ReLU 使用 |
| branch | 0 | Add 的结果还有另一条消费者分支 |
| visible | 0 | Add 的结果本身是可见输出 |
| reverse | 0 | ReLU 位于 Add 之前 |

[改写后的 JSON](data/graphs.json) · [逐图决策](data/fusion-audit.json)

## 数值误差

使用导师给定的全局下标公式生成投影值和偏置，共 317,447 个输出位置。以全精度 Bias+ReLU 为共同参考。FP8 仅变换投影值，采用 E4M3FN、scale 1、最近偶数舍入和有限值饱和。置零的判据为绝对值严格小于 0.25。组合策略先解码再置零。所有路径继续以高精度执行偏置相加与 ReLU。表中的零值比例按对应形状的全部输出计算。[实验工作说明](../../coursework/briefs/实验工作说明.pdf) · [ONNX E4M3FN 格式说明](https://onnx.ai/onnx/technical/float8.html)

| 形状 | FP8 RMSE | 置零 RMSE | FP8 后置零 RMSE | 原始及 FP8 输出零值 | 置零及组合输出零值 |
| --- | ---: | ---: | ---: | ---: | ---: |
| decode 1×768 | 0.01761 | 0.03396 | 0.03826 | 51.042% | 51.172% |
| prefill 64×768 | 0.01794 | 0.03625 | 0.04045 | 50.559% | 50.875% |
| long 256×1024 | 0.01795 | 0.03624 | 0.04044 | 50.554% | 50.872% |
| tail 7×769 | 0.01787 | 0.03581 | 0.04002 | 50.920% | 51.087% |

每种形状的最大绝对误差均为 FP8 的 0.0625、置零和组合的 0.21875。按本批输入，叠加量化没有在置零基础上增加输出零值，RMSE 反而增加。置零发生在加偏置前，输出零值也受偏置和 ReLU 影响。比较范围为导师给定 Bias+ReLU 子图的 CPU 数值模拟。[全部指标及分母](data/precision.csv)

## 验证与复算

原配边界表中第三周的 13 项全部通过。额外覆盖 256 个字节位型、252 个带符号舍入中点、阈值前后、非相邻图节点与多消费者分支。WSL2 上以 CPU PyTorch 2.7.1 的 E4M3FN 编解码交叉核对全部位型、舍入中点与 16 行统计。[边界核对](data/boundary-checks.json) · [实验协议](data/protocol.json) · [产物清单](data/artifact-manifest.json)

从仓库根目录执行以下命令。构建命令要求新的空路径。复算读取已提交产物并重新计算全部结果。

```bash
python -m coursework.week03.run build results/week03
python "coursework/工具/lab.py" graph results/week03/graphs.json
python -m coursework.week03.run verify reports/week03/data
python -m unittest discover -s tests
```

## 第二周修订版衔接复核

第三周从第二周公开 PR 的最新提交 `97b8432` 开始。2026-12-12 再次对照 PR 头和本地祖先，复算第二周 234 项交付清单、880 个归档原文件以及三套实验统计。第二周修订的口径继续适用，CPU decode 的 P50 同为 0.9 µs，GPU decode 的 host 配对区间包含 1，稳定加速尚未建立。[第二周审查记录](https://github.com/ClareXUse/bert-ffn-cuda-lab/pull/70#issuecomment-7413466085) · [第二周验收入口](../week02/ACCEPTANCE.md)

第二周的整包复算应在第二周交付提交 `97b8432` 的检出目录运行。该清单也锁定了当时的根目录说明文件。在第三周工作区复算时，使用上节的第三周命令。

在 WSL2 用 GCC 15.2 重新编译第二周的 C++ `candidate.hpp` 测试入口，对四种形状和四条精度路径执行 16 组跨周核对。原图、改写图和 C++ 候选在 **1,269,788 个输出位置**均一致，C++ 输出前后哨兵保持原值。这些是输出正确性核对，第二周的计时与 GPU 补测结论见原交付。[实际运行记录](cross-week.json)

```bash
mkdir -p results/week03-native
c++ -O2 -std=c++17 -Wall -Wextra -Werror coursework/week03/native_probe.cpp -o results/week03-native/native-probe
python -m coursework.week03.crosscheck results/week03-native/native-probe reports/week03/data results/week03-native/receipt.json
```
