"""Build the focused daily delivery from existing measurements; never runs GPU jobs."""
import csv
import hashlib
import io
import json
from pathlib import Path
import re
import shutil
import subprocess
import zipfile

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'reports/round02/3090-validation'
OUT = ROOT / 'deliveries/2026-12-01'


def digest(data):
    return hashlib.sha256(data).hexdigest()


def csv_bytes(rows):
    stream = io.StringIO(newline='')
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode('utf-8')


def latex(text):
    return ''.join({'\\':r'\textbackslash{}','&':r'\&','%':r'\%',
                    '$':r'\$','#':r'\#','_':r'\_','{':r'\{','}':r'\}',
                    '~':r'\textasciitilde{}','^':r'\textasciicircum{}',
                    '⁻':r'\textsuperscript{-}','⁶':r'\textsuperscript{6}'}.get(c,c) for c in text)


def paragraph(text):
    parts = []
    start = 0
    for match in re.finditer(r'\[([^\]]+)\]\((https://[^)]+)\)',text):
        parts.append(latex(text[start:match.start()]))
        parts.append(r'\href{'+match[2]+'}{'+latex(match[1])+'}')
        start = match.end()
    parts.append(latex(text[start:]))
    return ''.join(parts)


def build_tex():
    lines = (OUT/'REPORT.md').read_text(encoding='utf-8').splitlines()
    body = []
    in_table = False
    for line in lines:
        if line.startswith('|'):
            cells = [c.strip() for c in line.strip('|').split('|')]
            if all(re.fullmatch(r':?-+:?', c) for c in cells):
                body.append(r'\midrule')
                continue
            if not in_table:
                columns = 'll'+'r'*(len(cells)-2)
                body.append(r'\begin{center}\small\setlength{\tabcolsep}{5pt}\begin{tabular}{'+columns+r'}\toprule')
                in_table = True
            body.append(' & '.join(latex(c) for c in cells)+r' \\')
            continue
        if in_table:
            body.append(r'\bottomrule\end{tabular}\end{center}')
            in_table = False
        if line.startswith('# '):
            body.append(r'\begin{center}{\Large\bfseries '+latex(line[2:])+r'}\end{center}')
        elif line.startswith('## '):
            if line == '## BERT-base GPU 后续实验':
                body.append(r'\newpage')
            body.append(r'\section*{'+latex(line[3:])+'}')
        else:
            body.append(paragraph(line))
    header = r'''\documentclass[UTF8,a4paper,zihao=5,fontset=windows]{ctexart}
\usepackage[left=19mm,right=19mm,top=16mm,bottom=18mm]{geometry}
\usepackage{booktabs,amsmath}
\usepackage[hidelinks]{hyperref}
\setlength{\parskip}{4pt}
\setlength{\emergencystretch}{2em}
\linespread{1.08}
\ctexset{section={format=\large\bfseries,beforeskip=8pt,afterskip=4pt}}
\begin{document}
'''
    (OUT/'daily-report.tex').write_text(header+'\n'.join(body)+'\n\\end{document}\n',encoding='utf-8',newline='\n')
    temp = ROOT/'tmp/daily-20261201'
    temp.mkdir(parents=True,exist_ok=True)
    result = subprocess.run(['xelatex','-interaction=nonstopmode','-halt-on-error',
                             '-output-directory',str(temp),str(OUT/'daily-report.tex')],
                            cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,
                            encoding='utf-8',errors='replace')
    (temp/'compile.log').write_text(result.stdout,encoding='utf-8')
    if result.returncode:
        raise RuntimeError(result.stdout[-5000:])
    shutil.copyfile(temp/'daily-report.pdf',OUT/'daily-report.pdf')


def build_cpu_package():
    paths = {
        **{'coursework/工具/'+name:'coursework/工具/'+name
           for name in ['bench.cpp','candidate.hpp','element.cuh','lab.py']},
        'coursework/输入/形状.csv':'coursework/输入/形状.csv',
        **{'scripts/'+name:'scripts/'+name for name in ['summarize_coursework.py','summarize.py']},
        **{'tests/'+name:'tests/'+name for name in ['test_coursework_summary.py','test_summary.py']},
        **{'reports/week01-cpu-8945hs-wsl/'+name:'data/'+name
           for name in ['base1.csv','base2.csv','summary.csv']},
    }
    contents = {}
    origins = []
    for source,target in paths.items():
        data = (ROOT/source).read_bytes()
        contents[target] = data
        origins.append({'file':target,'source':source,'bytes':len(data),'sha256':digest(data)})
    contents['source-records.json'] = (json.dumps(origins,ensure_ascii=False,indent=2)+'\n').encode('utf-8')
    contents['README.md'] = '''# CPU Bias + ReLU 基础任务附件

C++ 基线和 lab.py 来自导师提供的工具。本次交付为 base 路径复现、正确性检查、两轮计时和统计。
candidate.hpp、element.cuh 是编译依赖，不表示本次有融合性能结果或 GPU 实现。

已保存数据来自 AMD Ryzen 9 8945HS、Ubuntu/WSL2、GCC 13.3.0，编译参数 -O2 -std=c++17。
每种形状预热 10 次、采样 50 次，四种形状、两轮共 400 条。最大绝对误差为 0。
P50/P95 使用最近秩，单位 µs；吞吐为 tokens × 10^6 / P50(µs)。summary.csv 保留 round=0/1。

## 复算原始数据（Python 标准库，不需要 GPU）

从解压后的根目录执行：

```bash
python scripts/summarize_coursework.py data/base1.csv data/base2.csv --out summary-recomputed.csv
python -m unittest discover -s tests -v
```

summary-recomputed.csv 应与 data/summary.csv 的全部统计一致。
source-records.json 记录原文件位置及 SHA256；manifest.json 记录本包文件哈希。

## 重新测量（Linux / WSL + GCC）

使用新目录，不覆盖原数据：

```bash
mkdir -p results/new-cpu-run
g++ -O2 -std=c++17 coursework/工具/bench.cpp -o results/new-cpu-run/bench
python coursework/工具/lab.py bench results/new-cpu-run/bench base results/new-cpu-run/base1.csv
python coursework/工具/lab.py bench results/new-cpu-run/bench base results/new-cpu-run/base2.csv
python scripts/summarize_coursework.py results/new-cpu-run/base1.csv results/new-cpu-run/base2.csv --out results/new-cpu-run/summary.csv
```

历史测量未锁频、未隔离桌面负载；long 两轮 P50 相差约 8.15%，不能解读为优化收益。
该包不包含模型、GPU 测量或 CUDA 占位文件。
'''.encode('utf-8')
    manifest = [{'file':name,'bytes':len(data),'sha256':digest(data)} for name,data in sorted(contents.items())]
    contents['manifest.json'] = (json.dumps(manifest,ensure_ascii=False,indent=2)+'\n').encode('utf-8')
    with zipfile.ZipFile(OUT/'cpu-code-and-data.zip','w',zipfile.ZIP_DEFLATED) as archive:
        for name,data in sorted(contents.items()):
            info = zipfile.ZipInfo(name,date_time=(2026,12,1,0,0,0))
            info.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(info,data)
    print(f'CPU attachment: {len(contents)} files, {(OUT/"cpu-code-and-data.zip").stat().st_size} bytes')


def main():
    plan = json.loads((SOURCE/'plan.json').read_text(encoding='utf-8'))
    analysis = json.loads((SOURCE/'analysis.json').read_text(encoding='utf-8'))
    assert len(plan['jobs']) == 55 and analysis['status'] == 'completed'
    contents = {}
    origins = []

    def add_source(path, target):
        data = path.read_bytes()
        contents[target] = data
        origins.append({'source':path.relative_to(ROOT).as_posix(),'file':target,
                        'bytes':len(data),'sha256':digest(data)})

    scripts = ['run_round2.py','round2_probe.py','round2_analysis.py','analyze_round2.py',
               'analyze_ffn_trace.py','profile_utils.py','environment.py','summarize.py']
    for name in scripts:
        add_source(ROOT/'scripts'/name,'scripts/'+name)
    for name in ['test_round2_analysis.py','test_ffn_trace.py','test_profile_summary.py','test_summary.py']:
        add_source(ROOT/'tests'/name,'tests/'+name)
    add_source(ROOT/'requirements.txt','requirements.txt')
    for name in ['analysis.json','audit.json','requirements-observed.log','gpu-telemetry.csv',
                 'post-run-observation.json','trace-manifest.json']:
        add_source(SOURCE/name,'data/'+name)
    add_source(ROOT/'reports/home-3090-wsl-20261201/profile/ffn-float32-b1-s128.kernels.json',
               'profiles/round01-ffn-b1-s128-fp32/kernels.json')

    raw = []
    source_raw = []
    for job in plan['jobs']:
        folder = SOURCE/job['directory']
        if job['mode'] in ('eager','graph'):
            data = (folder/'raw.csv').read_bytes()
            source_raw.append({'source':(folder/'raw.csv').relative_to(ROOT).as_posix(),
                               'bytes':len(data),'sha256':digest(data)})
            for row in csv.DictReader(io.StringIO(data.decode('utf-8'))):
                raw.append({'process':job['directory'],'case':job['case'],'mode':job['mode'],
                            'warmup':job['warmup'],'repetition':job['repetition'],**row})
        elif job['mode'] == 'profile':
            for name in ['kernels.json','gaps.json','ffn-layers.json']:
                if (folder/name).exists():
                    add_source(folder/name,'profiles/'+job['case']+'/'+name)
    assert len(raw) == 9000
    contents['data/timing-raw.csv'] = csv_bytes(raw)
    process_rows = []
    comparisons = []
    for group in analysis['timing']:
        comparisons.append({k:v for k,v in group.items() if k != 'process_summaries'})
        for item in group['process_summaries']:
            process_rows.append({'case':group['case'],'mode':group['mode'],
                                 'warmup':group['warmup'],**item})
    assert len(process_rows) == 45 and len(comparisons) == 15
    contents['data/process-summary.csv'] = csv_bytes(process_rows)
    contents['data/comparison.csv'] = csv_bytes(comparisons)
    contents['data/precision.csv'] = csv_bytes(analysis['precision'])
    contents['data/source-records.json'] = (json.dumps({'measurement_commit':plan['source_commit'],
        'packaged_source_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        'note':'Merged raw CSV preserves each numeric cell as its original string; process identifies the source file. '
               'Current source includes the post-run CUDA Driver attribution fix; timing probe is unchanged.',
        'raw_sources':source_raw,'copied_files':origins},ensure_ascii=False,indent=2)+'\n').encode('utf-8')
    contents['README.md'] = '''# 12 月 1 日实验附件

先看外部的日报。本附件仅保留 RTX 3090 第二轮相关代码与数据。

## 数据

- data/comparison.csv：15 个条件的进程 P50 比较；单位 ms。
- data/process-summary.csv：45 个计时进程各自统计。
- data/timing-raw.csv：9,000 条原始计时合并表，保留原始数值字符串与来源进程。
- data/precision.csv：五组 FP16/FP32 误差。
- profiles/：五组 kernel/间隙摘要及三组编码器逐层 FFN 归属。
- profiles/round01-ffn-b1-s128-fp32/：日报引用的首轮 GEMM 构成摘要，与本轮计时分开。
- data/analysis.json、audit.json：原有汇总与检查记录。audit 中 29 项测试指完整项目；此包只附相关测试子集。
- data/source-records.json：来源、源码提交与文件哈希。

大型 trace 与模型权重不附带；trace 文件大小和哈希见 data/trace-manifest.json。
秒级状态是全流程记录，包含加载、预热和 profiling，不能直接解释为计时区间的背景干扰。

## 复算已保存数据（无需 GPU）

在解压后的根目录运行：

```bash
python verify_data.py
python -m unittest discover -s tests -v
```

## 新测量（须 RTX 3090 / Linux CUDA 环境）

原环境：Python 3.12.16、PyTorch 2.7.1+cu126、Transformers 4.57.6、safetensors 0.8.0。
完整环境见 data/requirements-observed.log。先安装与驱动匹配的 CUDA PyTorch，再安装其余依赖。
源码通过 git 记录版本，因此解压后需先建立本地提交：

```bash
git init
git add .
git -c user.name=Reviewer -c user.email=reviewer@example.invalid commit -m "Import daily experiment snapshot"
```

先按固定 revision 下载公开模型（约数百 MB）：

```bash
python -c "from huggingface_hub import snapshot_download; snapshot_download('google-bert/bert-base-uncased', revision='86b5e0934494bd15c9632b12f734a8a67f723594', local_dir='models/bert-base-uncased', allow_patterns=['config.json','model.safetensors'])"
python scripts/run_round2.py --model models/bert-base-uncased --local-files-only --require-gpu-name 3090 --out results/new-run
python scripts/analyze_round2.py results/new-run --out results/new-run/analysis.json
```

输出目录必须不存在或为空，不覆盖既有记录。以上命令会执行完整 55 个子进程；只想核对日报无需重新测量。
本包不含自定义 CUDA 算子，不要求 nvcc。接下来开发融合算子时需另行准备编译工具链。
'''.encode('utf-8')
    contents['.gitignore'] = b'models/\nresults/\n.venv/\n__pycache__/\n*.pyc\n'
    contents['verify_data.py'] = (ROOT/'scripts/verify_daily_data.py').read_bytes()
    manifest = [{'file':name,'bytes':len(data),'sha256':digest(data)} for name,data in sorted(contents.items())]
    contents['manifest.json'] = (json.dumps(manifest,indent=2)+'\n').encode('utf-8')
    with zipfile.ZipFile(OUT/'code-and-data.zip','w',zipfile.ZIP_DEFLATED) as archive:
        for name,data in sorted(contents.items()):
            info = zipfile.ZipInfo(name,date_time=(2026,12,1,0,0,0))
            info.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(info,data)
    build_cpu_package()
    build_tex()
    package_manifest = [{'file':p.name,'bytes':p.stat().st_size,'sha256':digest(p.read_bytes())}
                        for p in sorted(OUT.iterdir()) if p.is_file() and p.name != 'artifact-manifest.json']
    (OUT/'artifact-manifest.json').write_text(json.dumps(package_manifest,indent=2)+'\n',encoding='utf-8',newline='\n')
    print(json.dumps({'delivery':str(OUT),'package_files':len(contents),'raw_samples':len(raw),
                      'package_bytes':(OUT/'code-and-data.zip').stat().st_size}))


if __name__ == '__main__':
    main()
