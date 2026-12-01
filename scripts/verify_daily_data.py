"""Verify the daily export, recomputing per-process and group statistics without a GPU."""
import csv
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import statistics
from scripts.round2_analysis import timing_summary


def main():
    root = Path(__file__).resolve().parent
    manifest = json.loads((root/'manifest.json').read_text(encoding='utf-8'))
    for entry in manifest:
        data = (root/entry['file']).read_bytes()
        assert len(data) == entry['bytes'] and hashlib.sha256(data).hexdigest() == entry['sha256'], entry['file']
    groups = defaultdict(list)
    with (root/'data/timing-raw.csv').open(encoding='utf-8',newline='') as handle:
        for row in csv.DictReader(handle):
            groups[row['process']].append(row)
    assert len(groups) == 45 and sum(map(len,groups.values())) == 9000
    summaries = {}
    with (root/'data/process-summary.csv').open(encoding='utf-8',newline='') as handle:
        for row in csv.DictReader(handle):
            summaries[(row['case'],row['mode'],int(row['warmup']),int(row['repetition']))] = row
    medians = defaultdict(list)
    for process,rows in groups.items():
        assert len(rows) == 200
        first = rows[0]
        key = (first['case'],first['mode'],int(first['warmup']),int(first['repetition']))
        assert all((r['case'],r['mode'],int(r['warmup']),int(r['repetition'])) == key for r in rows)
        result = timing_summary(rows)
        for name,value in result.items():
            assert math.isclose(value,float(summaries[key][name]),rel_tol=1e-12,abs_tol=1e-12),(process,name)
        medians[key[:3]].append(result['gpu_p50_ms'])
    with (root/'data/comparison.csv').open(encoding='utf-8',newline='') as handle:
        comparisons = list(csv.DictReader(handle))
    assert len(comparisons) == 15
    for row in comparisons:
        values = medians[(row['case'],row['mode'],int(row['warmup']))]
        assert len(values) == 3
        expected = {'median_of_process_p50_ms':statistics.median(values),
                    'min_process_p50_ms':min(values),'max_process_p50_ms':max(values),
                    'p50_range_over_median':(max(values)-min(values))/statistics.median(values)}
        for key,value in expected.items():
            assert math.isclose(value,float(row[key]),rel_tol=1e-12,abs_tol=1e-12),key
    print(f'PASS: {len(manifest)} file hashes; 9000 raw samples; 45 process summaries; 15 comparisons')


if __name__ == '__main__':
    main()
