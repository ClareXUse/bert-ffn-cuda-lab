"""Recalculate the lane comparison from the saved HTTP task and event receipts."""

import argparse
import json
from pathlib import Path

from probe import QUEUE_WAIT, verify, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = {}
    for path in sorted(Path(__file__).with_name("receipts").glob("*.json")):
        record = json.loads(path.read_bytes())
        result = verify(record["receipts"], record["foreign_status"])
        if record["queue_limit_seconds"] != QUEUE_WAIT or any(record[key] != value for key, value in result.items()):
            raise ValueError(f"Decision or queue time changed for {path.name}")
        rows[path.stem] = {"model": record["model"], "policy": record["policy"], **result}
    expected = {"fifo-before": "expired", "fifo-real-before": "expired", "fifo-after": "parallel",
                "fifo-real-after": "parallel", "round-robin-before": "parallel", "round-robin-after": "parallel",
                "fifo-wsl-after": "parallel"}
    if {key: row["outcome"] for key, row in rows.items()} != expected:
        raise ValueError("Unexpected stored comparison set or outcomes")
    result = {"queue_limit_seconds": QUEUE_WAIT, "validated_tasks": 3 * len(rows), "runs": rows}
    write_json(args.output, result)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
