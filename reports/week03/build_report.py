"""Build the review report from the recorded CSV; no experiment is run here."""
from pathlib import Path
import csv
import json
import subprocess

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / 'reports/week03/graph-index-validation-20261213'
OUT = ROOT / 'output/pdf'
OUT.mkdir(parents=True, exist_ok=True)
BASE = 'https://github.com/ClareXUse/bert-ffn-cuda-lab/tree/1573985e55fee085dd2bcf790e2b899abc35c0cc'
rows = list(csv.DictReader((DATA / 'precision.csv').open(encoding='utf-8')))
names = {'fp8': 'FP8', 'threshold': '阈值置零', 'fp8_then_threshold': 'FP8 后置零'}
table = '\n'.join(
    f"{r['case']} ${r['tokens']}\\times {r['hidden']}$ & {names[r['path']]} & "
    f"{float(r['max_abs']):.5f} & {float(r['rmse']):.6f} & "
    f"{100*float(r['output_zero_rate']):.4f}\\% \\\\" for r in rows)
scaling = json.loads((DATA / 'pass-scaling.json').read_text(encoding='utf-8'))
pass_table = '\n'.join(
    f"{'可融合' if r['family']=='fusable' else '中间值可见'} & {r['nodes']:,} & "
    f"{r['legacy_median_ms']:.3f} & {r['indexed_median_ms']:.3f} \\\\" for r in scaling['summary'])
tex = r''' \documentclass[UTF8,a4paper,zihao=5,fontset=windows]{ctexart}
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
徐宗豪\quad 2026 年 12 月 13 日修订\quad 实验日期：12 月 12--13 日
\end{center}
\section*{一、任务与实现}
本周按任务书实现独立图改写 Pass，并比较 E4M3FN 量化、阈值置零及两者组合的输出误差。实验在 Windows、Python 3.11.9 下使用标准库运行；本页是导师基础任务，修订验证另列第 2 页。本次没有新增 GPU 测量，CPU Pass 耗时单独比较。

按本轮反馈，Pass 一次建立消费者索引和图输出集合，只在 Add$(x,b)$ 的中间值不可见、且唯一消费者为 Relu 时替换为 BiasRelu，保留原输出名及拓扑，并从深拷贝副本重建节点以避免共享对象。四张图用导师原脚本检查，12 组全部可见输出一致；再次改写没有新增融合，图结构保持不变。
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
\href{%%BASE%%/coursework/week03}{实现代码}、\href{%%BASE%%/reports/week03/graph-index-validation-20261213/precision.csv}{完整精度 CSV}及\href{%%BASE%%/reports/week03/graph-index-validation-20261213}{图文件、日志和复现说明}已按固定版本整理。
\newpage
\begin{center}
{\Large\bfseries 图改写修订与补充验证}\\[3pt]
消费者索引、对象隔离与 CPU Pass 耗时
\end{center}
\section*{一、修订内容与检查范围}
初版在每个 Add 节点内重新扫描整图寻找消费者，最坏为二次遍历；同时用列表检查图输出，多输出时也有重复线性查询。本次改为一次建立消费者索引与输出集合。索引保留每次输入使用，$\mathrm{Add}(t,t)$ 仍计两次，避免去重后改变融合条件。正常哈希查询条件下，分析与改写对节点、输入边和输出条目总量为线性，另有图深拷贝的代价。

另一处问题是先深拷贝图，重建列表时却取了原图的未融合节点，导致两图共享对象。现从副本的节点列表重建，并测试两个方向的后续修改。此前测试只检查改写时输入不变，没有覆盖返回后的引用隔离和规模增长，因而漏掉了这两处问题。
\section*{二、回归结果与数值复核}
修订后 15 项自动化测试通过，包括重复输入边、非相邻融合、多消费者、多输出与可见性、非法拓扑、幂等，以及节点、输出列表和嵌套元数据的双向修改隔离。两项隔离测试和一项遍历次数测试放回旧实现均失败，失败日志保留。原有 254 个有限 FP8 码、252 个相邻中点及两侧、9 条任务边界记录仍通过。

另生成 64 张固定种子的混合结构图，新旧改写结果和审计逐项相等，192 组可见输出对照通过。重新生成的 12 行精度数据与初版一致，整数计算路径复算也通过；原四图输出、融合数和幂等结果不变。复算脚本中按行扫描 CSV 的查询也改为预建索引，固定 12 行本来不是性能瓶颈。
\section*{三、不同规模的 Pass 耗时}
两类合成图分别允许全部融合，或将 Add 中间值全部列为可见输出、禁止融合。Windows / Python 3.11.9，5 个独立子进程；每模式、形状预热 1 次，再测 3 次，共 180 条。各进程交替新旧顺序。表中先取每进程中位数，再取五进程中位数，单位 ms；计时覆盖整个 rewrite 调用，含校验与深拷贝，输出比较和写盘在计时外。
\begin{center}\small\setlength{\tabcolsep}{7pt}
\begin{tabular}{lrrr}\toprule
图族 & 节点数 & 旧版 / ms & 修订版 / ms \\\midrule
%%PASS_TABLE%%
\bottomrule\end{tabular}
\end{center}
另行记录容器访问次数，4,096 节点时，输入节点访问由 8,409,088 次降为 16,384 次；三个规模均满足修订版 $4V$ 次访问，输出查询不再逐元素比较列表。计数运行与计时分开。背景负载未隔离，小样本墙钟仍有波动；这是 Python 处理合成图的耗时，不是 GPU kernel 或模型推理收益。
\section*{四、后续安排与复现入口}
后续由另一执行者按固定提交复现并交导师复审，本次仍为开发自检。第二周 CPU 循环与计时前分派的对照继续单独跟进；量化缩放与实际模型指标另做实验，不从本批数值表外推。旧报告、旧代码及第二处反馈到达前的中间测量均单独保留。

\href{%%BASE%%/reports/week03/graph-index-validation-20261213}{修订结果与复现说明}包含 180 条原始耗时、统计与遍历计数、15 项测试、旧版失败回放和源码摘要；\href{%%BASE%%/reports/week03/run_revision_validation.py}{一键验证脚本}要求指定新的输出目录，避免覆盖原始结果。初版报告保留在 \path{output/pdf/archive/}。本次未新增 CUDA、BERT 或 profiler 性能数据，尚未获得独立人员或导师复审验收。
\end{document}
'''.replace('%%TABLE%%', table).replace('%%PASS_TABLE%%', pass_table).replace('%%BASE%%', BASE)
(OUT / 'week03-report.tex').write_text(tex, encoding='utf-8', newline='\n')
for _ in range(2):
    subprocess.run(['xelatex', '-interaction=nonstopmode', '-halt-on-error',
                    '-output-directory=' + str(OUT), str(OUT / 'week03-report.tex')],
                   cwd=ROOT, check=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
print(OUT / 'week03-report.pdf')
