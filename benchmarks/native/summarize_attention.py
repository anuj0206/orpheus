"""Summarize paired M5.3 trials for review against the INT8 latency gates."""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
from statistics import median


def read(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines()]


def stats(samples):
    assert all(math.isfinite(x) and x > 0 for x in samples)
    return dict(n=len(samples), median=round(median(samples), 5),
                p95=round(sorted(samples)[math.ceil(.95 * len(samples)) - 1], 5))


def sweep(rows):
    groups = defaultdict(dict)
    for r in rows:
        key = r["case"], r["length"], r["bucket"]
        name = f"{r['threads']}x{r['splits']}" if r["threads"] else "ref"
        series = groups[key].setdefault(name, [])
        assert r["round"] == len(series)
        series.append(r["us"])
    for (kind, length, bucket), series in groups.items():
        assert len(series) == 11 and all(len(v) == 11 for v in series.values())
        values = {k: stats(v)["median"] for k, v in series.items()}
        yield dict(kind=kind, length=length, bucket=bucket, n=11, median_us=values)


def windows(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[r["precision"], r["case"], r["fixed"], r["plan"]].append(r)
    for (mode, case, fixed, plan), trials in groups.items():
        control = groups[mode, case, fixed, "ref"]
        assert [r["round"] for r in trials] == list(range(len(control)))
        times = stats([r["wall_ms"] for r in trials])
        base = stats([r["wall_ms"] for r in control])
        yield dict(precision=mode, case=case, fixed64=fixed, plan=plan,
                   identical=all(r["match"] for r in trials),
                   equal_work=all(r["equal_work"] for r in trials),
                   steps=trials[0]["steps"], workspace=trials[0]["workspace"],
                   wall_ms=times, decode_ms=stats([r["decode_ms"] for r in trials]),
                   wins=sum(a["wall_ms"] < b["wall_ms"] for a,b in zip(trials,control)),
                   median_gain_pct=round(100*(1-times["median"]/base["median"]), 3),
                   p95_gain_pct=round(100*(1-times["p95"]/base["p95"]), 3))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="+", type=Path)
    for path in parser.parse_args().files:
        rows = read(path)
        for row in (sweep if "us" in rows[0] else windows)(rows):
            print(json.dumps(dict(trial=path.stem, **row), separators=(",", ":")))
