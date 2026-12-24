"""Reduce the local M8.0 runs to timings and counters. Never export prompts or audio."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
from statistics import median

ROOT = Path("build/m8")
STAGES = ("frontend", "conv", "blocks", "cross_kv", "prompt")
CONTROLS = ("short-0", "long-1")
COMMON = ("device", "driver_api", "runtime", "precision", "policy", "model", "workspace", "graphs")


def read(name):
    meta, *rows = map(json.loads, (ROOT / f"{name}.jsonl").read_text().splitlines())
    return {k: meta[k] for k in COMMON}, meta, rows


def dist(values):
    v = sorted(values)
    return {k: round(x, 4) for k, x in zip(("min", "median", "p95", "max"),
            (v[0], median(v), v[(95*len(v)-1)//100], v[-1]))}


def timings(rows):
    assert all(not r["trace"] and r["budget"] == rows[0]["budget"] for r in rows)
    preview = [r["preview"] for r in rows if r["preview"] >= 0]
    return dict(samples=len(rows), cases=len(set(r["case"] for r in rows)), warmups_per_case=2,
                budget=rows[0]["budget"], stops=dict(Counter(r["stop"] for r in rows)),
                prompt_tokens=dist(r["prompt_tokens"] for r in rows),
                steps=dist(r["steps"] for r in rows), scheduled=dist(r["scheduled"] for r in rows),
                wall_ms=dist(r["wall"] for r in rows),
                first_preview_ms=dist(preview) if preview else None, with_preview=len(preview),
                within_ms={t: sum(r["wall"] <= t for r in rows) for t in (50, 100, 150, 250)},
                gpu_ms={k: dist(r[k] for r in rows) for k in ("prefill_total", "decode")},
                marked_gpu_ms={k: dist(r["stages"][k] for r in rows) for k in STAGES},
                marked_minus_plain_wall_ms=dist(r["instrumented"]["wall"]-r["wall"] for r in rows))


def files(rows, marked):
    batch = [r for r in rows if r["instrumented"] == marked]
    assert len(batch) == len(set(r["file"] for r in batch)) == 12
    windows = [w for r in batch for w in r["windows"]]
    assert len(windows) == 24
    total = {k: sum(r[k] for r in batch) for k in ("wall", "input", "prompt_build", "midi")}
    for k in ("prefill_total", "decode"):
        total[k] = sum(w[k] for w in windows)
    if marked:
        for k in STAGES:
            total[k] = sum(w["stages"][k] for w in windows)
        assert abs(sum(total[k] for k in STAGES)-total["prefill_total"]) < 0.1
    return dict(samples=len(batch), seconds_per_file=30, warmups=0, windows=len(windows),
                steps=sum(w["steps"] for w in windows), realtime=round(360000/total["wall"], 3),
                wall_ms=dist(r["wall"] for r in batch), totals_ms={k: round(v, 4) for k, v in total.items()})


def startup(policy):
    runs = [read(f"start-{policy}-{i}") for i in range(3)]
    meta = runs[0][0]
    values = []
    for info, times, (a, b) in runs:
        assert info == meta and info["policy"] == policy and info["precision"] == "int8"
        assert (a["case"], b["case"]) == CONTROLS
        assert (a["steps"], a["stop"], b["steps"], b["stop"]) == (85, "eos", 499, "window")
        t = {k: times[k] for k in ("context", "load", "read", "validate", "upload", "setup", "warmup", "ready")}
        values.append(dict(t, short=a["wall"], long=b["wall"], first=times["ready"]+a["wall"],
                           both=times["ready"]+a["wall"]+b["wall"]))
    return dict(meta, workload="startup", samples=len(runs), warmups=0,
                wall_ms={k: dist(v[k] for v in values) for k in values[0]})


def counters():
    with (ROOT / "attention.csv").open() as f:
        units, *rows = csv.DictReader(line for line in f if line.startswith('"'))
    assert len(rows) == 18 and all("attention_kernel" in r["Kernel Name"] for r in rows)
    assert [r["Grid Size"] for r in rows] == ["(1500, 12, 1)"]*6 + ["(475, 12, 1)"]*12
    selected = {
        "gpu__time_duration.sum": "ns",
        "sm__cycles_elapsed.avg.per_second": "hz",
        "dram__bytes_read.sum": "byte",
        "l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum": "sector",
        "sm__throughput.avg.pct_of_peak_sustained_elapsed": "%",
        "dram__throughput.avg.pct_of_peak_sustained_elapsed": "%",
        "sm__warps_active.avg.pct_of_peak_sustained_active": "%",
        "smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct": "%",
        "smsp__warp_issue_stalled_barrier_per_warp_active.pct": "%",
        "lts__t_sector_hit_rate.pct": "%",
    }
    assert all(units[k] == v for k, v in selected.items())
    # Check the same sequence with the independent Systems launch audit.
    for role, group in (("encoder", rows[:6]), ("prompt_self", rows[6::2]), ("prompt_cross", rows[7::2])):
        medians = {k: round(median(float(r[k].replace(",", "")) for r in group), 4) for k in selected}
        yield dict(workload="prefix-1159-100", role=role, launches=len(group), median=medians)


def report(use_counters):
    for policy in ("eager", "full", "lazy"):
        yield startup(policy)
    for name, cases, repeats in (("windows", (*CONTROLS, "silence-0"), 9), ("bf16", CONTROLS, 5)):
        info, _, rows = read(name)
        assert Counter(r["case"] for r in rows) == {k: repeats for k in cases}
        for case in cases:
            yield dict(info, workload=case, **timings([r for r in rows if r["case"] == case]))
    info, _, rows = read("files")
    for marked in (False, True):
        yield dict(info, workload="files", marked=marked, **files(rows, marked))
    keys = {f"prefix-{r['file']}-{ms}" for r in rows for ms in (100, 150)}
    for budget, repeats in ((1, 3), (16, 4), (4096, 2)):
        meta, _, trials = read(f"prefix{budget}")
        assert meta == info and all(r["live"] and r["budget"] == budget for r in trials)
        assert Counter(r["case"] for r in trials) == {k: repeats for k in keys}
        for lookahead in ("all", "100", "150"):
            group = [r for r in trials if lookahead == "all" or r["case"].endswith("-"+lookahead)]
            yield dict(info, workload="prefix", lookahead_ms=lookahead, **timings(group))
        if budget == 4096:
            # Keep enough detail to distinguish repeated outliers from independent cases.
            audit_meta, _, replay = read("audit")
            assert audit_meta == info and Counter(r["case"] for r in replay) == Counter(keys)
            for key in sorted(keys):
                group = [r for r in trials if r["case"] == key]
                evidence, = [r for r in replay if r["case"] == key]
                assert all((r["steps"], r["stop"]) == (evidence["steps"], evidence["stop"]) for r in group)
                yield dict(info, workload=key, audit=evidence, **timings(group))
    if use_counters:
        for row in counters():
            yield dict(info, profiler="ncu", **row)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--driver", required=True)
    parser.add_argument("--power", required=True)
    parser.add_argument("--counters", action="store_true")
    args = vars(parser.parse_args())
    for result in report(args.pop("counters")):
        print(json.dumps(dict(args, **result), separators=(",", ":")))
