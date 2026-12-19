# 第四周复现

运行位置为仓库根目录。原任务要求Python 3.9+及C++17；本次完整构建和采样实际验证于WSL2、Python 3.14.4、GCC 15.2，Windows Python 3.10用于只读复算。macOS、Python 3.9及其他编译器组合尚未实测。第四周使用Python标准库，无需安装仓库面向模型实验的requirements.txt、PyTorch或CUDA。

检出`codex/week04-validation`分支的本报告所在版本；分享结果时附带具体提交号。已有源码可直接执行只读核验，它不会重测性能或改写原始记录：

```bash
python3 -m coursework.week04.verify_delivery
```

Windows原生相同入口可用`python`。只读核验涵盖三批基础数据、六次效率运行、源码与产物指纹、每次输出、统计和报告表格；结果一致不表示历史运行的时延可在任何机器逐位复现。

新建一个不含第三方包的环境，然后在Linux/WSL/macOS执行测试。`results/`已被Git忽略；不需要激活环境：

```bash
python3 -m venv --without-pip results/week04-env
results/week04-env/bin/python -m unittest discover -s tests
```

本次实际使用的最小环境中，[安装包清单](efficiency-20261219/minimal-environment.json)为空，73项测试通过且无跳过。完整测试含原共享库2项和行列版共享库1项本地编译检查，Windows原生或无C++编译器会跳过这3项；跳过不能当作本地构建验证。

单次基础协议保持原实现及四形状三路径：

```bash
results/week04-env/bin/python -m coursework.week04.lab run results/week04-new-baseline
results/week04-env/bin/python -m coursework.week04.lab verify results/week04-new-baseline
```

效率实验一次执行三轮配对、共六次全新进程运行。测量源码为`2a6c6d3d6bdfa05eff84edd3bd01c596dde29aa7`；当前交付仍保留相同采集代码和比较计划，源码指纹在每次运行中校验。运行前Git工作区须干净，输出目录必须不存在：

```bash
results/week04-env/bin/python -m coursework.week04.efficiency run results/week04-new-efficiency
results/week04-env/bin/python -m coursework.week04.efficiency verify results/week04-new-efficiency
```

若使用Windows创建的Git工作树并从WSL运行，Linux git可能无法解析.git中的Windows路径；在run命令末尾加`--git git.exe`，或传入可用的Windows Git可执行文件路径。普通Linux检出不需要此选项。编译器可用`--cxx /path/to/c++`指定，两版本必须共用同一编译器和选项。首次跨系统入口失败已保留在[失败记录](efficiency-20261219/failed-wsl-git.json)，没有把失败运行计入样本。

运行目录保留.so/.dylib、构建日志、原始回包指纹、预热、各进程库指纹和比较表；公开数据保留除二进制外的相同证据。复算若找到本地库会额外核对其指纹。任何failure.json、缺失样本、输出不匹配或清单不一致均不得作为成功的效率实验。换机器、解释器或编译器后，新的库指纹及延迟可能改变；不要求新运行重现历史二进制指纹。

本轮工作区在测量前后均干净。频率、全系统后台负载未固定，CPU亲和性集合及计时器实现记录在[index.json](efficiency-20261219/data/index.json)。不重复运行来筛选更漂亮的数字；若下一轮需要判断稳定性，应先固定负载与资源条件，再登记新计划，并保留本轮退化结果。
