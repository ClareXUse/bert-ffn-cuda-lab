"""Read-only verification of Week 4's delivery files and both recorded runs."""
import hashlib
import json
from pathlib import Path

from .lab import verify


def main():
    root = Path(__file__).resolve().parents[2]
    report = root / "reports/week04"
    manifest = json.loads((report / "delivery-manifest.json").read_bytes())
    for name, expected in manifest["files"].items():
        path = (root / name).resolve()
        if not path.is_relative_to(root.resolve()):
            raise ValueError("manifest path escapes repository")
        data = path.read_bytes()
        actual = {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
        if actual != expected:
            raise ValueError("delivery file differs: " + name)
    verify(report / "data")
    verify(report / "validation-20261218/data")
    print(f"Verified {len(manifest['files'])} delivery files; historical and clean-build runs remain separate")


if __name__ == "__main__":
    main()
