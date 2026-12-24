"""Summarize paired Orpheus graph trials. Run from the repository root."""
from collections import defaultdict
import argparse
import json
import math
from pathlib import Path
from statistics import median


def summarize(rows, keys):
    stats = {}
    for k in keys:
        values = sorted(r[k] for r in rows)
        assert all(math.isfinite(v) and v >= 0 for v in values)
        stats[k] = dict(median=round(median(values), 6),
                        p95=round(values[math.ceil(0.95 * len(values)) - 1], 6))
    return stats


def load(path):
    return list(map(json.loads, path.read_text(encoding="utf-8-sig").splitlines()))


def report(directory, precision):
    # Same machine and build as the timing runs. Read device metadata from
    # the native comparison so the timing loop stays free of device queries.
    info = load(directory / f"{precision}-verify.jsonl")[0]
    assert info["precision"] == precision
    device = {key: info[key] for key in ("gpu", "driver_api", "runtime")}
    groups = defaultdict(list)
    for name in ("startup", "graphs"):
        for r in load(directory / f"{precision}-{name}.jsonl"):
            assert r["precision"] == precision
            groups[r["benchmark"], r.get("case"), r["mode"]].append(r)
    policies = {"eager": (0, 0), "c1": (1, 1), "c2": (4, 6), "c2-full": (6, 6), "c2-lazy": (0, 6)}
    for mode, (initial, total) in policies.items():
        rows = groups.pop(("startup", None, mode))
        assert [r["round"] for r in rows] == list(range(10))
        assert all((r["initial_graphs"], r["total_graphs"]) == (initial, total) for r in rows)
        yield dict(benchmark="startup", precision=precision, mode=mode, **device,
                   initial_graphs=initial, total_graphs=total, warmups=1, samples=len(rows),
                   **summarize(rows, ("ready_ms", "remaining_ms")))
    for case, prompt in (("short-0", 1), ("long-1", 439)):
        for workload in ("fixed64", "window"):
            c1 = groups[workload, case, "c1"]
            for mode in ("eager", "c1", "c2"):
                rows = groups.pop((workload, case, mode))
                assert [r["round"] for r in rows] == list(range(12))
                fields = ("stop", "steps", "scheduled", "poll", "polls")
                counts = {key: c1[0][key] for key in fields}
                assert all(all(r[key] == v for key, v in counts.items()) for r in rows)
                assert all(r["replays"] == rows[0]["replays"] for r in rows)
                for r in rows:
                    r["ms_per_step"] = r["decode_ms"] / (r["steps"] - 1)
                paired = {}
                if mode == "c2":
                    delta = [b["wall_ms"] - a["wall_ms"] for a, b in zip(c1, rows)]
                    paired = dict(median_delta_vs_c1_ms=round(median(delta), 6),
                                  faster_than_c1=sum(x < 0 for x in delta))
                yield dict(benchmark=workload, case=case, prompt=prompt, precision=precision, mode=mode,
                           **device, **counts, replays=rows[0]["replays"], warmups=1, samples=len(rows),
                           **summarize(rows, ("wall_ms", "prefill_ms", "decode_ms", "ms_per_step")), **paired)
    assert not groups


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    directory = parser.parse_args().directory
    for precision in ("int8", "bf16"):
        for row in report(directory, precision):
            print(json.dumps(row, separators=(",", ":")))
