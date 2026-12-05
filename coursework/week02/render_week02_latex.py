"""Build the week-two report in the original week-one LaTeX style.

Tables come from the already verified comparison CSV files. Requires XeLaTeX
and the Windows fonts used by the original report; no GPU or model is invoked.
"""
import csv
from pathlib import Path
import shutil
import subprocess

ROOT = Path(__file__).resolve().parents[2]
CASES = ("decode", "prefill", "long", "tail")
SHAPES = ("1 / 768", "64 / 768", "256 / 1024", "7 / 769")


def read(name):
    with (ROOT / "reports/week02/audit" / name / "comparison.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    return {(row["case"], row["clock"]): row for row in rows}


def table(columns, header, rows):
    lines = [r"\begin{center}\small\setlength{\tabcolsep}{5pt}",
             r"\begin{tabular}{" + columns + r"}\toprule", header + r" \\", r"\midrule"]
    lines.extend(" & ".join(row) + r" \\" for row in rows)
    lines.extend([r"\bottomrule\end{tabular}\end{center}"])
    return "\n".join(lines)


def latency_table(data, clock):
    rows = []
    for case, shape in zip(CASES, SHAPES):
        row = data[(case, clock)]
        values = [f"{float(row[f'{mode}_{q}_median']):.3f}"
                  for mode in ("base", "candidate") for q in ("p50", "p95")]
        ratio = float(row["base_p50_median"]) / float(row["candidate_p50_median"])
        rows.append([case, shape, *values, f"{ratio:.3f}"])
    return table("llrrrrr", r"场景 & $T$ / $H$ & base P50 & base P95 & 融合 P50 & 融合 P95 & 比值", rows)


def main():
    cpu, gpu = read("cpu"), read("gpu-isolated")
    host = []
    for case in CASES:
        row = gpu[(case, "host_wall_us")]
        interval = (f"{float(row['paired_geomean_speedup']):.3f} "
                    f"[{float(row['paired_bootstrap95_low']):.3f}, {float(row['paired_bootstrap95_high']):.3f}]")
        host.append([case, f"{float(row['base_p50_median']):.3f}",
                     f"{float(row['candidate_p50_median']):.3f}", interval])
    template = (ROOT / "reports/week02/report-template.tex").read_text(encoding="utf-8")
    for marker, content in [("%%CPU_TABLE%%", latency_table(cpu, "us")),
                            ("%%GPU_TABLE%%", latency_table(gpu, "device_us")),
                            ("%%HOST_TABLE%%", table("lrrr", r"场景 & base P50 / $\mu$s & 融合 P50 / $\mu$s & 配对几何均值 [95\% 区间]", host))]:
        if template.count(marker) != 1:
            raise ValueError("Expected one table marker: " + marker)
        template = template.replace(marker, content)
    output = ROOT / "output/pdf"
    output.mkdir(parents=True, exist_ok=True)
    tex = output / "week02-report.tex"
    tex.write_text(template, encoding="utf-8", newline="\n")
    compiler = shutil.which("xelatex")
    if compiler is None:
        raise RuntimeError("XeLaTeX is required, as for the original week-one report")
    logs = ROOT / "tmp/week02-latex"
    logs.mkdir(parents=True, exist_ok=True)
    for repeat in range(2):
        result = subprocess.run([compiler, "-interaction=nonstopmode", "-halt-on-error",
                                 "-output-directory=" + str(output), str(tex)], cwd=ROOT,
                                capture_output=True)
        (logs / f"build-{repeat + 1}.log").write_bytes(result.stdout + result.stderr)
        if result.returncode:
            raise RuntimeError(f"XeLaTeX failed; see {logs}")
    # Auxiliary files are regenerated; keep the deliverable directory focused.
    for suffix in (".aux", ".log", ".out"):
        path = tex.with_suffix(suffix)
        if path.exists():
            path.unlink()
    print(output / "week02-report.pdf")


if __name__ == "__main__":
    main()
