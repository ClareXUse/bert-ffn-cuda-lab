"""Execute the Week 2 CPU candidate on every Week 3 precision workload."""
import argparse
from array import array
import json
import platform
import runpy
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from .precision import input_patterns
from .run import GRAPHS, ROOT, SHAPES, csv_rows, digest, json_data, verify


def crosscheck(executable, artifacts):
    verify(artifacts)
    source = json.loads(GRAPHS.read_bytes())
    rewritten = json.loads((artifacts / "graphs.json").read_bytes())
    lab = ROOT / "工具/lab.py"
    evaluate = runpy.run_path(str(lab))["evaluate"]
    original = next(graph for graph in source if graph["id"] == "single")
    fused = next(graph for graph in rewritten if graph["id"] == "single")
    executed = []
    native_input = array("f")
    if native_input.itemsize != 4:
        raise ValueError("native Python float array must use 32-bit elements")

    with TemporaryDirectory(prefix="bert-week03-native-") as temp:
        input_path, output_path = Path(temp) / "input.bin", Path(temp) / "output.bin"
        for shape in csv_rows(SHAPES):
            tokens, hidden = int(shape["tokens"]), int(shape["hidden"])
            count = tokens * hidden
            bias, patterns = input_patterns(hidden)
            for path, pattern in patterns.items():
                repetitions, tail = divmod(count, len(pattern))
                x = pattern * repetitions + pattern[:tail]
                original_output = evaluate(original, x, bias)["y"]
                fused_output = evaluate(fused, x, bias)["y"]
                input_path.write_bytes(array("f", x).tobytes() + array("f", bias).tobytes())
                output_path.unlink(missing_ok=True)
                subprocess.run([str(executable.resolve()), str(count), str(hidden),
                                str(input_path), str(output_path)], check=True, timeout=30)
                native_output = array("f", output_path.read_bytes())
                if native_output.tolist() != original_output or fused_output != original_output:
                    raise ValueError(f"{shape['case']}/{path}: C++ or graph output differs")
                executed.append({"case": shape["case"], "path": path,
                                 "compared_elements": count, "max_abs": 0.0, "sentinels_intact": True})

    sources = [ROOT / "工具" / name for name in ("candidate.hpp", "element.cuh", "lab.py")]
    sources.extend(Path(__file__).with_name(name) for name in
                   ("native_probe.cpp", "crosscheck.py", "precision.py"))
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "executable_sha256": digest(executable.read_bytes()),
        "artifact_manifest_sha256": digest((artifacts / "artifact-manifest.json").read_bytes()),
        "source_sha256": {path.relative_to(ROOT).as_posix(): digest(path.read_bytes()) for path in sources},
        "cases": executed,
        "compared_elements": sum(row["compared_elements"] for row in executed),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable", type=Path)
    parser.add_argument("artifacts", type=Path)
    parser.add_argument("receipt", type=Path)
    args = parser.parse_args()
    result = crosscheck(args.executable, args.artifacts)
    with args.receipt.open("xb") as output:
        output.write(json_data(result))
    print(f"{len(result['cases'])} cross-week comparisons, {result['compared_elements']} output elements, zero error")


if __name__ == "__main__":
    main()
