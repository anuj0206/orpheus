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


def report(directory, precision, replay=False):
    # Same machine and build as the timing runs. Read device metadata from
    # the native comparison so the timing loop stays free of device queries.
    info = load(directory / f"{precision}-verify.jsonl")[0]
    assert info["precision"] == precision
    device = {key: info[key] for key in ("gpu", "driver_api", "runtime")}
    groups = defaultdict(list)
    for name in (("replay",) if replay else ("startup", "graphs")):
        for r in load(directory / f"{precision}-{name}.jsonl"):
            assert r["precision"] == precision
            groups[r["benchmark"], r.get("case"), r["mode"]].append(r)
    policies = {"eager": (0, 0), "c1": (1, 1), "c2": (4, 6), "c2-full": (6, 6), "c2-lazy": (0, 6)}
    if replay:
        policies = {"A": (6, 6), "B": (12, 12), "C": (12, 12)}
    for mode, (initial, total) in policies.items():
        rows = groups.pop(("startup", None, mode))
        assert [r["round"] for r in rows] == list(range(9 if replay else 10))
        assert all((r["initial_graphs"], r.get("total_graphs", r["initial_graphs"])) == (initial, total)
                   for r in rows)
        yield dict(benchmark="startup", precision=precision, mode=mode, **device,
                   initial_graphs=initial, total_graphs=total, warmups=1, samples=len(rows),
                   **summarize(rows, ("ready_ms",) if replay else ("ready_ms", "remaining_ms")))
    for case, prompt in (("short-0", 1), ("long-1", 439)):
        for workload in ("fixed64", "window"):
            baseline = "A" if replay else "c1"
            control = groups[workload, case, baseline]
            for mode in (("A", "B", "C") if replay else ("eager", "c1", "c2")):
                rows = groups.pop((workload, case, mode))
                assert [r["round"] for r in rows] == list(range(12))
                fields = ("stop", "steps", "scheduled", "poll", "polls")
                counts = {key: control[0][key] for key in fields}
                assert all(all(r[key] == v for key, v in counts.items()) for r in rows)
                assert all(r["replays"] == rows[0]["replays"] for r in rows)
                for r in rows:
                    r["ms_per_step"] = r["decode_ms"] / (r["steps"] - 1)
                paired = {}
                if replay:
                    launches = sum(rows[0]["replays"])
                    grouped = rows[0]["grouped_launches"]
                    assert all(r["grouped_launches"] == grouped for r in rows)
                    assert launches + 3 * grouped == counts["scheduled"] - 1
                    assert (grouped == 0) == (mode == "A")
                    paired.update(launches=launches, grouped_launches=grouped)
                if mode in ("c2", "B", "C"):
                    delta = [b["wall_ms"] - a["wall_ms"] for a, b in zip(control, rows)]
                    paired[f"median_delta_vs_{baseline}_ms"] = round(median(delta), 6)
                    paired[f"faster_than_{baseline}"] = sum(x < 0 for x in delta)
                yield dict(benchmark=workload, case=case, prompt=prompt, precision=precision, mode=mode,
                           **device, **counts, replays=rows[0]["replays"], warmups=1, samples=len(rows),
                           **summarize(rows, ("wall_ms", "prefill_ms", "decode_ms", "ms_per_step")), **paired)
    assert not groups


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--replay", action="store_true", help="compare A/B/C instead of eager/C1/C2")
    args = parser.parse_args()
    for precision in ("int8", "bf16"):
        for row in report(args.directory, precision, args.replay):
            print(json.dumps(row, separators=(",", ":")))
