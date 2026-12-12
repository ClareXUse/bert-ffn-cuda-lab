"""Run upstream's offline experiment 1 unchanged; export no raw log text.

Do not run corpus/build.py: the checked-in manifest and builder differ.
No launcher, injector, SMTP, or configuration-loading function is invoked.
"""
import argparse
from collections import Counter
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import re
import subprocess
import sys
import time


def digest(path):
    data = path.read_bytes()
    return {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}


def git(root, *args):
    return subprocess.check_output(
        ["git", "-c", f"safe.directory={root.as_posix()}", "-C", str(root), *args],
        text=True, encoding="utf-8").strip()


def normalized_hash(log):
    # A diagnostic heuristic, NOT an assertion that these are independent groups.
    text = re.sub(r"\b0x[0-9a-fA-F]+\b", "<HEX>", log)
    text = re.sub(r"\d+(?:\.\d+)?", "<N>", text)
    text = " ".join(text.split())
    return hashlib.sha256(text.encode()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tool", type=Path, required=True)
    p.add_argument("--evaluation", type=Path, required=True)
    p.add_argument("--tool-commit", required=True)
    p.add_argument("--eval-commit", default="f402b79fec11832bfb30aa02a8ca5fc6b4548a41")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    for root, expected in [(args.tool, args.tool_commit), (args.evaluation, args.eval_commit)]:
        if git(root, "rev-parse", "HEAD") != expected:
            raise ValueError(f"Unexpected checkout: {root}")
        if git(root, "status", "--porcelain", "--untracked-files=no"):
            raise ValueError(f"Tracked upstream modifications: {root}")
    args.output.mkdir(parents=True, exist_ok=False)
    sys.path[:0] = [str(args.evaluation.resolve()), str(args.tool.resolve())]
    from eval import exp1_classifier, metrics
    from eval.classes import CLASSES
    from eval.classifiers import all_classifiers
    from eval.dataset import load
    from gpualert import parse_errors
    assert Path(parse_errors.__file__).resolve() == (args.tool / "gpualert/parse_errors.py").resolve()

    exp1_classifier.RESULTS = args.output / "upstream"
    samples = load()
    if len({s["id"] for s in samples}) != len(samples):
        raise ValueError("Duplicate manifest id")
    started = time.perf_counter()
    upstream = exp1_classifier.run(samples)
    elapsed = time.perf_counter() - started
    rows = []
    timings = {}
    classifiers = all_classifiers()
    predictions = {c.name: c.predict(samples) for c in classifiers}
    for c in classifiers:
        durations = []
        for _ in range(5):
            start = time.perf_counter()
            repeated = c.predict(samples)
            durations.append(time.perf_counter() - start)
            assert repeated == predictions[c.name]
        timings[c.name] = {"batch_n": len(samples), "batch_seconds": durations,
                           "scope": "Warm CPU classification only; excludes log I/O and evaluation"}
    for i, sample in enumerate(samples):
        rows.append({"id": sample["id"], "source": sample["source"], "reference": sample["mode"],
                     "true_exit_code": sample.get("true_exit_code"),
                     "log_file": digest(args.evaluation / sample["log_path"]),
                     "normalized_log_sha256": normalized_hash(sample["log"]),
                     "predictions": {name: pred[i] for name, pred in predictions.items()}})
    results = []
    for source in ["all"] + sorted({s["source"] for s in samples}):
        indices = [i for i, s in enumerate(samples) if source == "all" or s["source"] == source]
        truth = [samples[i]["mode"] for i in indices]
        for name, preds in predictions.items():
            predicted = [preds[i] for i in indices]
            prf = metrics.per_class_prf(truth, predicted)
            present = sorted(set(truth))
            results.append({"source": source, "classifier": name, "n": len(indices),
                            "present_classes": len(present),
                            "macro_f1_fixed_15": metrics.macro_f1(truth, predicted),
                            "macro_f1_present": sum(prf[c]["f1"] for c in present) / len(present),
                            "accuracy": metrics.accuracy(truth, predicted),
                            "correct": sum(a == b for a, b in zip(truth, predicted))})
    referenced = {s["log_path"] for s in samples}
    logs = {x.relative_to(args.evaluation).as_posix() for x in (args.evaluation / "corpus").rglob("*.log")}
    audit = {"manifest_n": len(samples), "classes": CLASSES,
             "source_counts": dict(Counter(s["source"] for s in samples)),
             "class_counts": dict(Counter(s["mode"] for s in samples)),
             "corpus_log_files": len(logs), "unreferenced_log_files": sorted(logs - referenced),
             "exact_unique_log_files": len({r["log_file"]["sha256"] for r in rows}),
             "numeric_whitespace_normalized_unique": len({r["normalized_log_sha256"] for r in rows}),
             "normalization_warning": "Heuristic similarity count, not independently verified incident count",
             "source_details": {source: {"n": sum(r["source"] == source for r in rows),
                 "exact_unique": len({r["log_file"]["sha256"] for r in rows if r["source"] == source}),
                 "normalized_unique": len({r["normalized_log_sha256"] for r in rows if r["source"] == source})}
                 for source in sorted({s["source"] for s in samples})},
             "limits": ["Builder mutates reference messages and randomly assigns GPU/driver metadata; do not claim hardware validation.",
                        "Checked-in labels differ from builder output; builder was not run.",
                        "Wild source documentation lacks per-example permalinks; not verified independent incidents.",
                        "Upstream sample bootstrap assumes independent records; template variants violate that interpretation.",
                        "Failure-only corpus does not validate normal/unknown rejection.",
                        "Fifteen symptom labels are not this project's two root-cause labels; no direct score comparison."]}
    receipt = {"tool_commit": args.tool_commit, "evaluation_commit": args.eval_commit,
               "experiment": "Original exp1_classifier.run; only output directory redirected",
               "python": platform.python_version(), "platform": platform.platform(),
               "packages": {n: importlib.metadata.version(n) for n in ["numpy", "matplotlib", "pydantic", "tomli", "tomli-w"]},
               "upstream_experiment_seconds": elapsed,
               "input_files": {name: digest(args.evaluation / name) for name in
                               ["corpus/labels.jsonl", "corpus/build.py", "corpus/wild/sources.md", "eval/exp1_classifier.py"]},
               "parser": digest(args.tool / "gpualert/parse_errors.py"),
               "runner": digest(Path(__file__)),
               "no_external_actions": "Offline parser only; no fault injection, subprocess jobs, configuration load, notifier, or SMTP"}
    for filename, data in [("predictions.json", rows), ("metrics.json", results),
                           ("audit.json", audit), ("receipt.json", receipt), ("timings.json", timings)]:
        (args.output / filename).write_bytes((json.dumps(data, ensure_ascii=False, indent=2) + "\n").encode())
    print(json.dumps({"sources": audit["source_counts"], "unique": audit["exact_unique_log_files"],
                      "normalized_unique": audit["numeric_whitespace_normalized_unique"],
                      "summary": upstream["summary"]}, indent=2))


if __name__ == "__main__":
    main()
