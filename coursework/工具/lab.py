"""仅使用 Python 标准库，在任意目录运行。"""
import argparse
import csv
import json
import math
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as source:
        return list(csv.DictReader(source))

def evaluate(graph, x, b):
    values = {"x": x, "b": b}
    for name, op, *args in graph["nodes"]:
        a = values[args[0]]
        if op == "Relu":
            out = [max(0, v) for v in a]
        elif op in ("Add", "BiasRelu"):
            bias = values[args[1]]
            out = [v + bias[i % len(bias)] for i, v in enumerate(a)]
            if op == "BiasRelu":
                out = [max(0, v) for v in out]
        else:
            raise ValueError(op)
        values[name] = out
    return {name: values[name] for name in graph["outputs"]}

def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="action", required=True)
    bench = sub.add_parser("bench")
    bench.add_argument("exe", type=Path)
    bench.add_argument("mode", choices=["base", "candidate"])
    bench.add_argument("out", type=Path)
    graph = sub.add_parser("graph")
    graph.add_argument("file", type=Path)
    args = parser.parse_args()
    if args.action == "bench":
        samples = []
        for shape in rows(ROOT / "输入/形状.csv"):
            call = [str(args.exe.resolve()), args.mode, shape["tokens"], shape["hidden"]]
            output = subprocess.run(call, capture_output=True, text=True, check=True)
            for row in csv.DictReader(output.stdout.splitlines()):
                samples.append(dict(case=shape["case"], mode=args.mode, **row))
        with args.out.open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=samples[0])
            writer.writeheader()
            writer.writerows(samples)
    else:
        source = json.loads((ROOT / "输入/图样例.json").read_text(encoding="utf-8"))
        result = json.loads(args.file.read_text(encoding="utf-8"))
        if len(result) != len(source) or {g["id"] for g in result} != {g["id"] for g in source}:
            raise ValueError("图编号不完整")
        for ref in source:
            g = next(item for item in result if item["id"] == ref["id"])
            for shift in (-17, 0, 11):
                x = [((i * 7 + shift) % 31 - 15) / 8 for i in range(18)]
                b = [-0.25, 0, 0.5]
                if evaluate(g, x, b) != evaluate(ref, x, b):
                    raise ValueError(ref["id"])
        print("4 张图、12 组输出一致；融合计数需另行核对。")

if __name__ == "__main__":
    main()
