"""Build the review report from the recorded CSV; no experiment is run here."""
from pathlib import Path
import csv
import subprocess

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / 'reports/week03/local-validation-20261212'
OUT = ROOT / 'output/pdf'
OUT.mkdir(parents=True, exist_ok=True)
BASE = 'https://github.com/ClareXUse/bert-ffn-cuda-lab/tree/b36cb980565f68764de41e181c5f5c4d8af997f0'
rows = list(csv.DictReader((DATA / 'precision.csv').open(encoding='utf-8')))
names = {'fp8': 'FP8', 'threshold': '阈值置零', 'fp8_then_threshold': 'FP8 后置零'}
table = '\n'.join(
    f"{r['case']} ${r['tokens']}\\times {r['hidden']}$ & {names[r['path']]} & "
    f"{float(r['max_abs']):.5f} & {float(r['rmse']):.6f} & "
    f"{100*float(r['output_zero_rate']):.4f}\\% \\\\" for r in rows)
tex = r'''\documentclass[UTF8,a4paper,zihao=5,fontset=windows]{ctexart}
\usepackage[left=19mm,right=19mm,top=16mm,bottom=17mm]{geometry}
\usepackage{booktabs,amsmath,amssymb,array}
\usepackage[hidelinks]{hyperref}
\setlength{\parindent}{2em}
\setlength{\parskip}{3pt}
\setlength{\emergencystretch}{2em}
\linespread{1.08}
\ctexset{section={format=\large\bfseries,beforeskip=8pt,afterskip=4pt}}
\pagestyle{plain}
\begin{document}
\begin{center}
{\Large\bfseries 第 3 周实验报告：图融合与低精度误差}\\[4pt]
徐宗豪\quad 2026 年 12 月 12 日整理\quad 实验日期：12 月 12 日
\end{center}
\section*{一、任务与实现}
本周按任务书实现独立图改写 Pass，并比较 E4M3FN 量化、阈值置零及两者组合的输出误差。实验在 Windows、Python 3.11.9 下使用标准库运行；本页是导师基础任务，补充检查另列第 2 页。本批没有 CUDA 运行或性能测量。

Pass 先统计消费者并检查图输出，只在 Add$(x,b)$ 的中间值不可见、且唯一消费者为 Relu 时替换为 BiasRelu，保留原输出名及拓扑。四张图用导师原脚本检查，12 组全部可见输出一致；再次改写没有新增融合，图结构保持不变。
\begin{center}\small
\begin{tabular}{lrrrr}\toprule
图样例 & single & branch & visible & reverse \\\midrule
首次融合数 & 1 & 0 & 0 & 0 \\
再次融合数 & 0 & 0 & 0 & 0 \\\bottomrule
\end{tabular}
\end{center}
\section*{二、实验设置与结果}
E4M3FN 编解码使用最近偶数舍入，有限值溢出饱和到 $\pm448$，缩放为 1；任务所给的 9 条 FP8 边界记录全部通过。输入按任务公式生成：$x_i=((i\bmod97)-48)/32$，$b_j=((j\bmod13)-6)/16$，参考输出为 $y_{t,h}=\max(0,x_{t,h}+b_h)$。仅量化 $x$，偏置和输出保持高精度。置零条件严格为 $|x|<0.25$；组合路径先编解码，再判断阈值。

表中误差均相对高精度参考；零值率指最终输出等于零的比例。四种形状、三条路径共 12 行，CSV 保留未舍入值。
\begin{center}\small
\setlength{\tabcolsep}{7pt}
\begin{tabular}{llrrr}\toprule
形状 & 路径 & 最大绝对误差 & RMSE & 输出零值率 \\\midrule
%%TABLE%%
\bottomrule\end{tabular}
\end{center}
\section*{三、误差来源与结果限制}
单独量化的最大误差为 0.0625；加入置零后为 0.21875，RMSE 也更大。固定输入中，$|x|<0.25$ 的值都可被 FP8 精确表示，置零却会改变它们；量化误差出现在另一些较大幅值输入上。因此组合路径增加了出错位置，并未相互抵消。该结论只针对本批输入。

置零后的输出零值率仅小幅增加，因为偏置可能使置零后的输入仍产生正输出。不能把输入置零比例直接当作输出稀疏率，更不能据此认定有加速。
\section*{四、代码与数据}
\href{%%BASE%%/coursework/week03}{实现代码}、\href{%%BASE%%/reports/week03/local-validation-20261212/precision.csv}{完整精度 CSV}及\href{%%BASE%%/reports/week03/local-validation-20261212}{图文件、日志和复现说明}已按固定版本整理。
\newpage
\begin{center}
{\Large\bfseries 图改写与低精度补充验证}\\[3pt]
边界测试、分组误差与统计复算
\end{center}
\section*{一、验证方法}
为避免编码器和参考值使用同一实现而相互掩盖错误，额外用有理数检查全部 254 个有限码的解码与往返，并检查正负 252 个相邻中点及各自两侧的舍入方向。测试还覆盖符号零、饱和、NaN、严格阈值，以及非相邻节点、可见中间值、多消费者、非法拓扑和重复定义。共 9 项自动化测试通过；这里的测试项数不等于边界样本数。

另写了一份不导入被测编解码、Pass 或精度模块的复算脚本，用 $1/512$ 为单位的整数及穷举码表重新计算 12 行结果。最大绝对误差、RMSE、输出零值率、形状和阈值均与 CSV 一致。输入与运行源码的 SHA256、命令、退出码和测试日志一并保留。此处是不同计算路径的自检，尚未经过另一执行者独立验收。
\section*{二、分组误差与结果}
按输入幅值分组后，prefill 的结果如下。每组误差仍对照原高精度输出；“零值状态变化”包含零变非零和非零变零，不是两次零值率的净差。
\begin{center}\small
\begin{tabular}{lrrr}\toprule
输入区间 & 元素数 & FP8 RMSE & 置零 RMSE \\\midrule
$|x|<0.25$ & 7,605 & 0 & 0.092165 \\
$0.25\leq|x|<1$ & 24,326 & 0.012753 & 0 \\
$|x|\geq1$ & 17,221 & 0.026242 & 0 \\\bottomrule
\end{tabular}
\end{center}
该形状中，FP8 没有改变输出的零值状态；阈值和组合路径各改变了 1,093 个位置，均来自小幅值组。量化误差与置零误差在本批固定输入上位置分离，所以组合 RMSE 的平方等于两种单独路径 RMSE 平方之和（浮点精度内）。四种形状均满足这一关系，但换输入后不一定成立。分组统计见\href{%%BASE%%/reports/week03/local-validation-20261212/error-diagnostics.json}{原始诊断结果}。

这些检查说明当前数值实现与任务约定一致，没有证明低精度方案适合真实模型。模型输出容差、任务指标、校准缩放及硬件收益都还需另做实验，不能由这张误差表推出。
\section*{三、结果范围与限制}
前两周主要检查 Bias + ReLU 的输出、索引和 CPU/CUDA 延迟。本周增加的是图上何时允许融合，以及改变数值表示后的误差。图 Pass 仅处理当前教学图格式，没有接入 PyTorch 编译器；E4M3FN 是软件编解码实验，没有使用原生 FP8 kernel。本次也没有新增 BERT、CUDA Graph 或 profiler 的性能数据。
\section*{四、后续安排与复现入口}
先由另一执行者按固定提交重放本批 CPU 实验，核对图输出、边界和 12 行精度结果，再记录跨端复现与独立验收。第二周尚待完成的 CPU 行列遍历、计时前分派对照继续单独跟进，不用本周数值实验替换性能结论。

扩展实验优先检查输入分布、量化缩放和阈值变化对误差的影响；如进一步接入实际模型，先确定可接受的输出或任务指标损失，再比较性能。诊断模型训练与推理 Runtime 扩展另行记录，本报告没有把尚未执行的训练或 GPU 路径列作完成项。

\href{%%BASE%%/reports/week03/local-validation-20261212/REPRODUCE.md}{复现命令}、\href{%%BASE%%/reports/week03/local-validation-20261212/metadata.json}{运行来源与文件摘要}、\href{%%BASE%%/reports/week03/local-validation-20261212/tests.log}{测试日志}及\href{%%BASE%%/reports/week03/local-validation-20261212/independent-recalculation.json}{统计复算结果}均可单独查看。
\end{document}
'''.replace('%%TABLE%%', table).replace('%%BASE%%', BASE)
(OUT / 'week03-report.tex').write_text(tex, encoding='utf-8', newline='\n')
for _ in range(2):
    subprocess.run(['xelatex', '-interaction=nonstopmode', '-halt-on-error',
                    '-output-directory=' + str(OUT), str(OUT / 'week03-report.tex')],
                   cwd=ROOT, check=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
print(OUT / 'week03-report.pdf')
