# 第 1 周交付说明

主报告为 [两页 PDF](../../output/pdf/week01-report.pdf)：第一页对应原任务的一页 CPU 基线说明，第二页记录沟通确认的 BERT GPU 扩展。表格由已有 CSV、JSON 生成，未新增 GPU 测量。

## 附件内容

- `coursework/`：原 C++ 基线、Python 驱动及输入文件。该目录包含任务提供的教学代码，CUDA 占位文件不表示已经完成自定义算子。
- `scripts/`：GPU 基线、汇总、结果检查和 trace 分析脚本。
- `tests/`：统计、完整性和 trace 归属测试。
- `reports/`：原始采样、汇总、环境记录与详细报告。
- `output/pdf/`：PDF、生成的 LaTeX 源文件，以及报告表格的数据来源哈希。

权重和大型 trace 不打包。报告里的性能分析依据已发布的 kernel 摘要与逐层归属结果；完整 trace 的文件名、大小和 SHA256 见对应 `profile/trace-manifest.json`，需要查看时间线时从执行机器另取。附件不包含私有协作仓库或运行凭据。

## CPU 基线复现

以下命令从项目根目录执行，使用 Linux/WSL 和 GCC；每次使用新目录保存结果。

```bash
mkdir -p results/week01-reproduction
g++ -O2 -std=c++17 coursework/工具/bench.cpp -o results/week01-reproduction/bench
python coursework/工具/lab.py bench results/week01-reproduction/bench base results/week01-reproduction/base1.csv
python coursework/工具/lab.py bench results/week01-reproduction/bench base results/week01-reproduction/base2.csv
python scripts/summarize_coursework.py results/week01-reproduction/base1.csv results/week01-reproduction/base2.csv --out results/week01-reproduction/summary.csv
```

## RTX 3090 复现

先按根目录 README 建立独立 CUDA PyTorch 环境，模型使用 `google-bert/bert-base-uncased`，固定 revision 为 `86b5e0934494bd15c9632b12f734a8a67f723594`。当前实验的 safetensors SHA256 为 `68d45e234eb4a928074dfd868cead0219ab85354cc53d20e772753c6bb9169d3`。

```bash
python scripts/benchmark.py --model google-bert/bert-base-uncased --revision 86b5e0934494bd15c9632b12f734a8a67f723594 --require-gpu-name 3090 --out results/3090-fp32-reproduction
python scripts/benchmark.py --model google-bert/bert-base-uncased --revision 86b5e0934494bd15c9632b12f734a8a67f723594 --require-gpu-name 3090 --dtype float16 --out results/3090-fp16-reproduction
python scripts/summarize.py results/3090-fp32-reproduction/raw.csv --out results/3090-fp32-reproduction/summary.csv
python scripts/validate_run.py results/3090-fp32-reproduction
python scripts/check_run.py results/3090-fp32-reproduction
python scripts/summarize.py results/3090-fp16-reproduction/raw.csv --out results/3090-fp16-reproduction/summary.csv
python scripts/validate_run.py results/3090-fp16-reproduction
python scripts/check_run.py results/3090-fp16-reproduction
python scripts/benchmark.py --model google-bert/bert-base-uncased --revision 86b5e0934494bd15c9632b12f734a8a67f723594 --require-gpu-name 3090 --batches 1 --lengths 128 --samples 10 --rounds 1 --profile --out results/3090-profile-reproduction
python scripts/analyze_ffn_trace.py results/3090-profile-reproduction/encoder-float32-b1-s128.trace.json --out results/3090-profile-reproduction/encoder-ffn-attribution.json
python -m unittest discover -s tests -v
```

profiling 与 benchmark 分开执行。Windows 与 WSL 的历史结果分别记录，复现配置以对应 metadata 为准。原 WSL 运行记录保留 `source_dirty=true`，原因及脚本校验说明见 WSL 详细报告。

## 重新生成报告

需要 Python 标准库、XeLaTeX、ctex、booktabs、geometry 和 Windows 中文字体（宋体、黑体等；其他系统可修改 fontset）。

```bash
python scripts/build_week01_report.py
mkdir -p tmp/pdfs
xelatex -interaction=nonstopmode -halt-on-error -output-directory=tmp/pdfs output/pdf/week01-report.tex
```

编译后将 `tmp/pdfs/week01-report.pdf` 复制到 `output/pdf/week01-report.pdf`。报告中的模型和运行源码版本仍以原始 metadata 为准，整理版本另行标注。

## 生成代码与数据附件

将交付文件提交到 Git 后执行 `python scripts/package_week01.py`，输出为 `output/packages/week01-code-and-data.zip`。脚本只打包明确列出的已提交目录，包内 `PACKAGE_MANIFEST.json` 记录来源提交及每个文件的 SHA256，`OPEN_FIRST.txt` 指向报告和复现说明。
