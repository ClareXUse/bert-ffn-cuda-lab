"""Recompute presentation tables from the fixed efficiency records."""
import statistics

from .efficiency import order, read


def outside_local_fraction(records, case):
    """Serial only: subtract nested intervals per request, never subtract quantiles."""
    values = []
    for row in records:
        if row["case"] == case and row["path"] == "serial":
            if len(row["workers"]) != 1:
                raise ValueError("serial request must have one local interval")
            wall, local = row["wall_ns"], row["workers"][0]["kernel_ns"]
            if not 0 < local <= wall:
                raise ValueError("local interval is outside request wall")
            values.append((wall - local) / wall)
    if len(values) != 20:
        raise ValueError("expected 20 serial requests per run")
    return sorted(values)[9]


def tables(directory):
    comparison = read(directory / "comparison.json")
    records = {(r["round"], r["variant"]): read(directory / r["directory"] / "raw.json") for r in order()}
    serial = ["|形状|原版请求P50 / P95 (µs)|行列版请求P50 / P95 (µs)|逐轮P50加速比范围|改善轮次|行列版等效token/s|",
              "|---|---:|---:|---:|---:|---:|"]
    paths = ["|形状|路径|原版请求P50 / P95 (µs)|行列版请求P50 / P95 (µs)|改善轮次|",
             "|---|---|---:|---:|---:|"]
    local = ["|形状|原版 / 行列版局部P50 (µs)|原版 / 行列版局部调用之外占比|",
             "|---|---:|---:|"]
    rounds = ["|形状|第1轮原版 / 行列版P50 (µs)|第2轮|第3轮|", "|---|---:|---:|---:|"]
    for case, cases in comparison.items():
        for path, entry in cases.items():
            times = [f"{entry[v]['median_run_p50_ns']/1000:.3f} / {entry[v]['median_run_p95_ns']/1000:.3f}"
                     for v in ("original", "rows")]
            paths.append(f"|{case}|{path}|{'|'.join(times)}|{entry['improved_rounds']}/3|")
            if path != "serial":
                continue
            ratios = entry["paired_p50_original_over_rows"]
            serial.append(f"|{case}|{'|'.join(times)}|{min(ratios):.4f}–{max(ratios):.4f}×|"
                          f"{entry['improved_rounds']}/3|{entry['rows']['equivalent_tokens_per_second']:.0f}|")
            fractions = [statistics.median(outside_local_fraction(records[(i, v)], case) for i in range(1, 4))
                         for v in ("original", "rows")]
            local.append(f"|{case}|{entry['original']['median_run_local_p50_ns']/1000:.3f} / "
                         f"{entry['rows']['median_run_local_p50_ns']/1000:.3f}|"
                         f"{fractions[0]*100:.1f}% / {fractions[1]*100:.1f}%|")
            rounds.append(f"|{case}|" + "|".join(f"{a/1000:.3f} / {b/1000:.3f}" for a, b in
                          zip(entry['original']['run_p50_ns'], entry['rows']['run_p50_ns'])) + "|")
    return {name: "\n".join(value) for name, value in (("serial", serial), ("paths", paths),
                                                       ("local", local), ("rounds", rounds))}


def verify_report(directory, report):
    text = report.read_text(encoding="utf-8")
    for name, table in tables(directory).items():
        actual = text.split(f"<!-- {name}-start -->\n", 1)[1].split(f"\n<!-- {name}-end -->", 1)[0]
        if table != actual:
            raise ValueError("efficiency report table differs: " + name)
    actual = {"measurement_source_commit": read(directory / "index.json")["source_commit"],
              "independent_runs": len(order()), "paired_rounds": len({r["round"] for r in order()}),
              "formal_requests": 0, "warmup_requests": 0, "formal_shard_receipts": 0,
              "warmup_shard_receipts": 0, "library_load_receipts": 0,
              "serial_p50_lower_than_two_process_case_runs": 0}
    for item in order():
        run = directory / item["directory"]
        for filename, count, shards in (("raw.json", "formal_requests", "formal_shard_receipts"),
                                       ("warmups.json", "warmup_requests", "warmup_shard_receipts")):
            rows = read(run / filename)
            actual[count] += len(rows)
            actual[shards] += sum(len(r["workers"]) for r in rows)
        actual["library_load_receipts"] += len(read(run / "metadata.json")["startup_receipts"])
        actual["serial_p50_lower_than_two_process_case_runs"] += sum(
            v["serial"]["wall_p50_ns"] < v["two_process"]["wall_p50_ns"]
            for v in read(run / "summary.json").values())
    recorded = read(directory.parent / "verification.json")
    if any(recorded[key] != value for key, value in actual.items()):
        raise ValueError("efficiency evidence counts differ")
    print("Verified all four efficiency report tables against individual run records")
