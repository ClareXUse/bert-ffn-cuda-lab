"""Generate the week-one LaTeX tables from committed experiment records."""
import csv
import hashlib
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'output' / 'pdf'


def rows(path):
    with (ROOT / path).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cpu = rows('reports/week01-cpu-8945hs-wsl/summary.csv')
    cpu_lines = []
    for case in ['decode', 'prefill', 'long', 'tail']:
        for r in sorted((r for r in cpu if r['case'] == case), key=lambda r: r['round']):
            cpu_lines.append(f"{case} & {r['tokens']} & {r['hidden']} & {int(r['round'])+1} & "
                             f"{float(r['p50_us']):.3f} & {float(r['p95_us']):.3f} & "
                             f"{float(r['tokens_per_s']):,.0f} " + r'\\')
    long = [float(r['p50_us']) for r in cpu if r['case'] == 'long']
    delta = (long[1] / long[0] - 1) * 100
    gpu_lines = []
    for dtype in ['fp32', 'fp16']:
        data = rows(f'reports/home-3090-wsl-20261201/{dtype}/summary.csv')
        for batch, seq in [(1, 128), (8, 512)]:
            for scope in ['encoder', 'ffn']:
                r = next(r for r in data if int(r['round']) == 0 and
                         int(r['batch']) == batch and int(r['sequence']) == seq and r['scope'] == scope)
                gpu_lines.append(f"{dtype.upper()} & {scope.upper() if scope == 'ffn' else scope} & "
                                 f"{batch}$\\times${seq} & {float(r['gpu_p50_ms']):.4f} & "
                                 f"{float(r['gpu_p95_ms']):.4f} & {float(r['wall_p50_ms']):.4f} " + r'\\')
    profile = ROOT / 'reports/home-3090-wsl-20261201/profile'
    attr = json.loads((profile/'encoder-ffn-attribution.json').read_text(encoding='utf-8'))
    kernels = json.loads((profile/'ffn-float32-b1-s128.kernels.json').read_text(encoding='utf-8'))
    ops = {'GEMM': 0., 'GELU': 0., 'LayerNorm': 0., 'Add': 0.}
    for k in kernels['kernels']:
        name = k['name'].lower()
        key = 'GEMM' if 'gemm' in name else 'GELU' if 'gelu' in name else 'LayerNorm' if 'layer_norm' in name else 'Add'
        ops[key] += k['total_us']
    op_lines = [f"{k} & {v:.3f} & {100*v/kernels['total_kernel_us']:.2f}\\% " + r'\\' for k,v in ops.items()]
    template = (ROOT/'reports/week01-delivery/report-template.tex').read_text(encoding='utf-8')
    replacements = {
        '@@CPU_ROWS@@': '\n'.join(cpu_lines), '@@GPU_ROWS@@': '\n'.join(gpu_lines),
        '@@OP_ROWS@@': '\n'.join(op_lines), '@@DELTA@@': f'{abs(delta):.2f}',
        '@@FFN_SHARE@@': f"{100*attr['ffn_share_of_kernel_sum']:.2f}",
        '@@KERNEL_TOTAL@@': f"{attr['total_kernel_us']:.3f}",
        '@@FFN_TOTAL@@': f"{attr['ffn_kernel_us']:.3f}",
        '@@SOURCE@@': subprocess.check_output(['git','rev-parse','--short=12','HEAD'],cwd=ROOT,text=True).strip(),
    }
    for key,value in replacements.items():
        template = template.replace(key,value)
    assert '@@' not in template
    (OUT/'week01-report.tex').write_text(template,encoding='utf-8',newline='\n')
    sources = [ROOT/'reports/week01-cpu-8945hs-wsl/summary.csv',
               ROOT/'reports/home-3090-wsl-20261201/fp32/summary.csv',
               ROOT/'reports/home-3090-wsl-20261201/fp16/summary.csv',
               profile/'encoder-ffn-attribution.json',profile/'ffn-float32-b1-s128.kernels.json']
    # Git publishes these text records with LF even when an older checkout has CRLF.
    manifest = [{'file':p.relative_to(ROOT).as_posix(),'sha256':hashlib.sha256(p.read_bytes().replace(b'\r\n',b'\n')).hexdigest(),
                 'text_newlines':'LF'} for p in sources]
    (OUT/'report-data-sources.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n',encoding='utf-8',newline='\n')
    print('Generated output/pdf/week01-report.tex from experiment CSV/JSON.')


if __name__ == '__main__':
    main()
