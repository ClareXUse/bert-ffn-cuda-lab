"""Recompute the external reproduction's metrics without importing upstream code."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path


def verify(root):
    rows = json.loads((root / 'predictions.json').read_text(encoding='utf-8'))
    audit = json.loads((root / 'audit.json').read_text(encoding='utf-8'))
    saved = json.loads((root / 'metrics.json').read_text(encoding='utf-8'))
    assert len(rows) == audit['manifest_n'] == len({r['id'] for r in rows})
    assert dict(Counter(r['source'] for r in rows)) == audit['source_counts']
    assert len({r['log_file']['sha256'] for r in rows}) == audit['exact_unique_log_files']
    assert len({r['normalized_log_sha256'] for r in rows}) == audit['numeric_whitespace_normalized_unique']
    assert len(saved) == (1 + len(audit['source_counts'])) * 4
    for result in saved:
        subset = [r for r in rows if result['source'] == 'all' or r['source'] == result['source']]
        pairs = [(r['reference'], r['predictions'][result['classifier']]) for r in subset]
        present = {a for a, b in pairs}
        assert present <= set(audit['classes'])
        assert {b for a, b in pairs} <= set(audit['classes']) | {'generic'}
        f1 = {}
        for label in audit['classes']:
            tp = sum(a == label and b == label for a, b in pairs)
            fp = sum(a != label and b == label for a, b in pairs)
            fn = sum(a == label and b != label for a, b in pairs)
            f1[label] = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.
        correct = sum(a == b for a, b in pairs)
        actual = dict(n=len(subset), present_classes=len(present), correct=correct,
                      accuracy=correct / len(subset),
                      macro_f1_fixed_15=sum(f1.values()) / len(f1),
                      macro_f1_present=sum(f1[c] for c in present) / len(present))
        for key, value in actual.items():
            if not math.isclose(value, result[key], abs_tol=1e-12, rel_tol=0):
                raise ValueError(f'Metric mismatch: {result["source"]}/{result["classifier"]}/{key}')
    return dict(records=len(rows), classifications=len(rows)*4, recomputed_metrics=len(saved))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('root', type=Path)
    a = p.parse_args()
    print(json.dumps(verify(a.root)))
