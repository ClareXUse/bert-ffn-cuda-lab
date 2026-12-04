"""Run fixed-Qwen development probes adapted from a public PyTorch Profiler report."""

import argparse
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--checkout", type=Path, default=REPO)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve(strict=True)
    sys.path.insert(0, str(args.checkout.resolve(strict=True)))

    from agent.eval_freeze import Case
    from agent.evaluate_answers import RELEASE_AGENT, dump, model_and_config, run_case
    from agent.runtime import ToolTransport

    db, corpus = root / "evidence.sqlite", root / "corpus.sqlite"
    model, configuration = model_and_config(root, db, corpus, [RELEASE_AGENT])
    transport = ToolTransport(root, db, corpus)
    results = {}
    for row in json.loads((HERE / "cases.json").read_bytes()):
        case = Case(**row)
        result = run_case(case, RELEASE_AGENT, model, transport, None)
        results[case.id] = result
        print(case.id, result["stop_reason"], result["answer"]["answer"], flush=True)
        dump(args.output, {"configuration": configuration, "results": results})
    assert model.describe() == configuration["model"]


if __name__ == "__main__":
    main()
