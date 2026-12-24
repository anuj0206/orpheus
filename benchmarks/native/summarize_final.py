"""Summarize M5.6 interleaved warm and fresh-process decoder measurements."""
import argparse
from itertools import accumulate
import json
from math import ceil
from pathlib import Path
from statistics import median

from run_final import MODES


def mid(samples):
    return round(median(samples), 3)


def rows(directory, precision, kind, n):
    with (directory / f"{precision}-{kind}.jsonl").open() as file:
        data = list(map(json.loads, file))
    assert len(data) == n and all(r["precision"] == precision and r["mode"] in MODES for r in data)
    return data


def series(samples, mode, n):
    result = sorted((s for s in samples if s["mode"] == mode), key=lambda s: s["round"])
    assert [r["round"] for r in result] == list(range(n))
    return result


def warm(directory, precision):
    samples = rows(directory, precision, "warm", 144)
    for case, steps in (("short-0", 85), ("long-1", 499)):
        for budget in ("window", "fixed64"):
            group = [s for s in samples if (s["case"], s["benchmark"]) == (case, budget)]
            count = 64 if budget == "fixed64" else steps
            assert all(s["steps"] == count and s["poll"] == 4 and
                       s["scheduled"] == ceil(count / 4) * 4 for s in group)
            wall = {}
            for mode in MODES:
                batch = series(group, mode, 12)
                times = wall[mode] = [s["wall_ms"] for s in batch]
                decode = [s["decode_ms"] for s in batch]
                yield dict(precision=precision, case=case, benchmark=budget, mode=mode,
                           rounds=len(times), choices=count, median_ms=mid(times),
                           p95_ms=round(sorted(times)[ceil(0.95 * len(times)) - 1], 3),
                           prefill_ms=mid(s["prefill_ms"] for s in batch), decode_ms=mid(decode),
                           choices_s=round(count * 1000 / median(times), 1),
                           decode_choices_s=round((count - 1) * 1000 / median(decode), 1),
                           saved_vs_eager_pct=round(100 * (1 - median(times) / median(wall["eager"])), 2),
                           wins_vs_eager=sum(t < e for t, e in zip(times, wall["eager"])))


def cold(directory, precision):
    samples = rows(directory, precision, "cold", 18)
    assert len({r["gpu"] for r in samples}) == 1
    for mode in MODES:
        batch = series(samples, mode, 6)
        assert all(s["graphs"] == (0 if mode == "eager" else 6) and len(s["windows_ms"]) == 3 and
                   s["model_bytes"] == batch[0]["model_bytes"] and
                   s["workspace_bytes"] == batch[0]["workspace_bytes"] for s in batch)
        prefixes = [[r["ready_ms"] + r["inputs_ms"] + t for t in accumulate(r["windows_ms"])]
                    for r in batch]
        if mode == "eager":
            baseline = prefixes
        wins = [sum(p[i] < e[i] for p, e in zip(prefixes, baseline)) for i in range(3)]
        yield dict(precision=precision, benchmark="cold", mode=mode, rounds=len(batch),
                   gpu=batch[0]["gpu"], graphs=batch[0]["graphs"],
                   **{k: mid(r[k] for r in batch) for k in
                      ("context_ms", "model_ms", "prepare_ms", "ready_ms", "inputs_ms")},
                   windows_ms=list(map(mid, zip(*(r["windows_ms"] for r in batch)))),
                   launch_through_ms=list(map(mid, zip(*prefixes))), wins_vs_eager=wins,
                   model_bytes=batch[0]["model_bytes"], workspace_bytes=batch[0]["workspace_bytes"],
                   device_delta_mib=[mid(v / 2**20 for v in values)
                                     for values in zip(*(r["device_delta_bytes"] for r in batch))])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    if not __debug__:
        parser.error("enable assertions to validate measurements")
    for precision in ("int8", "bf16"):
        for summarize in (warm, cold):
            for row in summarize(args.directory, precision):
                print(json.dumps(row, separators=(",", ":")))
