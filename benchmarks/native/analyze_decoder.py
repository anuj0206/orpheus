"""Reduce warmed single-stream Orpheus benchmarks and Nsight captures."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import sqlite3
from statistics import median


def plan(mode, rows):
    # Match the actual launch order in Decoder::Impl::block, including
    # cuBLAS calls with opaque kernel names. Reject unknown sequences.
    def projection(role, cast=True):
        if mode == "int8" and rows == 1:
            return [("gemv", role)]
        return ([("cast", "cast")] if cast else []) + (
            [("unpack", "unpack")] if mode == "int8" else []) + [("blas", role)]

    layer = [("norm", "norm"), *projection("qkv"), ("store", "self_kv"),
             ("attention", "self_attention"), ("blas", "self_out"), ("residual", "residual"),
             ("norm", "norm"), ("cast", "cast"), ("blas", "cross_query"),
             ("attention", "cross_attention"), ("blas", "cross_out"), ("residual", "residual"),
             ("norm", "norm"), *projection("mlp_up"), ("gelu", "gelu"),
             *projection("mlp_down", False), ("residual", "residual")]
    return [("embedding", "embedding"), *(layer * 6), ("norm", "norm"),
            ("cast", "cast"), ("blas", "vocab"), ("select", "select")]


AUDIO = [("cast", "audio_cast")] + [("blas", "audio_kv"), ("blas", "audio_kv"), ("store", "audio_store")] * 6


def milliseconds(ns):
    return round(ns / 1e6, 6)


def profile(path, runs):
    case, interval = path.stem.split("-p")
    mode, name = case.split("-", 1)
    poll = int(interval)
    matches = [r for r in runs if r["precision"] == mode and r["case"] == name and r["poll"] == poll]
    base = matches[0]
    for r in matches:
        assert r["guard"] and all(base[k] == r[k] for k in
                                  ("steps", "prompt", "polls", "scheduled", "stop", "gpu", "samples"))
    db = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
    (begin, end), = db.execute("SELECT start,end FROM NVTX_EVENTS WHERE text='orpheus.generate'")
    api = db.execute("""SELECT start,end,value,correlationId FROM CUPTI_ACTIVITY_KIND_RUNTIME
                        JOIN StringIds ON nameId=id WHERE start >= ? AND end <= ?
                        AND (value LIKE 'cuda%' OR value LIKE 'cuLaunchKernel%')
                        ORDER BY start""", (begin, end)).fetchall()
    kernels = db.execute("""SELECT start,end,value,correlationId,gridX,gridY FROM CUPTI_ACTIVITY_KIND_KERNEL
                            JOIN StringIds ON shortName=id ORDER BY start""").fetchall()
    copies = db.execute("""SELECT start,end,bytes,correlationId FROM CUPTI_ACTIVITY_KIND_MEMCPY
                           ORDER BY start""").fetchall()
    db.close()
    # All traffic on one stream. Never add concurrent host time to the device timeline.
    timeline = sorted((a, b) for a, b, *_ in kernels + copies)
    assert all(s >= prev and e >= s for prev, (s, e) in zip([begin] + [e for _, e in timeline], timeline))
    assert timeline[-1][1] <= end
    assert len(copies) == base["polls"] + 4 and copies[2][2] == 1500 * 768 * 4
    host = Counter()
    launches = {}
    polls = {cid for _, _, _, cid in copies[3:-1]}
    poll_api = 0
    prev = begin
    for a, b, fn, cid in api:
        assert prev <= a <= b
        prev = b
        op = fn.split("_v")[0]
        if op.startswith(("cudaLaunchKernel", "cuLaunchKernel")):
            launches[cid] = a
        if cid in polls:
            assert op == "cudaMemcpyAsync"
            poll_api += b - a
        host[op] += b - a
    assert len(launches) == len(kernels)
    assert sum("StreamSynchronize" in f for _, _, f, _ in api) == base["polls"] + 1
    host["outside_tracked_apis"] = end - begin - sum(host.values())
    setup = AUDIO + plan(mode, base["prompt"])
    step = plan(mode, 1)
    assert len(kernels) == len(setup) + (base["scheduled"] - 1) * len(step)
    totals = {stage: Counter() for stage in ("prefill", "decode", "overshoot")}
    gaps = Counter()
    edge_steps = Counter()
    early = 0
    for i, (a, b, kernel, cid, gx, gy) in enumerate(kernels):
        index, offset = divmod(i - len(setup), len(step)) if i >= len(setup) else (-1, i)
        kind, role = (setup if index < 0 else step)[offset]
        if kind == "blas":
            assert not kernel.endswith("_kernel"), (i, role, kernel)
        else:
            assert kernel == kind + "_kernel", (i, role, kernel)
        if kind == "attention":
            assert gy == 12 and gx == (base["prompt"] if index < 0 else 1)
        stage = "prefill" if index < 0 else "decode" if index + 1 < base["steps"] else "overshoot"
        totals[stage][role] += b - a
        if stage == "decode" and role in ("self_attention", "cross_attention"):
            if index < 32:
                edge_steps["first32_" + role] += b-a
            if index >= base["steps"] - 33:
                edge_steps["last32_" + role] += b-a
        if i:
            last = kernels[i-1][1]
            if index >= 0 and offset == 0 and (index+1) % poll == 0:
                # Subtract actual poll copy time from the select-to-embedding gap.
                x, y, _, _ = copies[2 + (index+1)//poll]
                assert last <= x <= y <= a
                gaps["poll"] += a - last - (y-x)
            else:
                gaps["prefill" if index < 0 else "decode"] += a - last
                early += max(0, min(a, launches[cid]) - last)
    # Include host boundary costs, the three initial uploads and final readbacks.
    gaps["edges"] = kernels[0][0] - begin + end - kernels[-1][1] - sum(
        b-a for a, b, *_ in copies[:3] + copies[-2:])
    device = {stage: sum(times.values()) for stage, times in totals.items()}
    device["copies"] = sum(b-a for a, b, *_ in copies)
    device["gaps"] = sum(gaps.values())
    assert sum(device.values()) == end - begin and min(gaps.values()) >= 0
    return dict(trace=path.stem, wall_ms=milliseconds(end-begin),
                baseline_ms=median(r["wall_p50_ms"] for r in matches),
                launches=len(kernels), prefill_launches=len(setup),
                launches_per_step=len(step), polls=base["polls"], steps=base["steps"], scheduled=base["scheduled"],
                device_ms={k: milliseconds(v) for k, v in device.items()},
                gaps_ms={k: milliseconds(v) for k, v in gaps.items()},
                nonpoll_gap_before_launch_api_ms=milliseconds(early),
                attention_us_per_call={k: round(v/(32*6*1000), 3) for k, v in edge_steps.items()},
                host_poll_copy_ms=milliseconds(poll_api),
                host_ms={k: milliseconds(v) for k, v in host.items()},
                kernels_ms={s: {k: milliseconds(v) for k, v in c.items()} for s, c in totals.items()})


METRICS = dict(duration_ns="gpu__time_duration.sum", sm_pct="sm__throughput.avg.pct_of_peak_sustained_elapsed",
               dram_pct="dram__throughput.avg.pct_of_peak_sustained_elapsed",
               occupancy_pct="sm__warps_active.avg.pct_of_peak_sustained_active",
               l2_hit_pct="lts__t_sector_hit_rate.pct",
               long_scoreboard_pct="smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct",
               waves="launch__waves_per_multiprocessor")


def compute(path, phase):
    # One layer of the INT8 long fixture. Include embedding and omit final norm/head.
    prompt = 439 if phase == "prefill" else 1
    layout = plan("int8", prompt)
    first = layout[:1 + (len(layout)-5)//6]
    with path.open(encoding="utf-8-sig") as f:
        units, *rows = csv.DictReader(line for line in f if line.startswith('"'))
    assert units[METRICS["duration_ns"]] == "ns" and len(rows) == len(first)
    for i, ((kind, role), row) in enumerate(zip(first, rows)):
        assert int(row["ID"]) == i
        if kind != "blas":
            assert kind + "_kernel" in row["Kernel Name"]
        if kind == "attention":
            assert row["Grid Size"] == f"({prompt}, 12, 1)"
        yield dict(phase=phase, offset=i, role=role, blocks=int(row["launch__grid_size"].replace(",", "")),
                   **{label: float(row[k].replace(",", "")) for label, k in METRICS.items()})


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="folder with MODE-bench.jsonl and MODE-CASE-pPOLL.sqlite")
    args = parser.parse_args()
    paths = sorted(args.directory.glob("*-p*.sqlite"))
    if not paths:
        parser.error("no profiles found")
    runs = []
    for source in sorted(args.directory.glob("*-bench*.jsonl")):
        run = source.stem.split("-bench")[1].lstrip("-") or "1"
        for line in source.read_text(encoding="utf-8-sig").splitlines():
            runs.append(dict(run=int(run), **json.loads(line)))
    results = [profile(path, runs) for path in paths]
    with (args.directory / "systems.jsonl").open("w", newline="\n") as out:
        for record in results:
            print(json.dumps(record, separators=(",", ":")), file=out)
    write_csv(args.directory / "timing.csv", sorted(runs, key=lambda r: (r["run"], r["precision"])))
    phases = ("prefill", "decode")
    if any((args.directory / f"{p}-ncu.csv").exists() for p in phases):
        write_csv(args.directory / "compute.csv", [row for p in phases for row in
                                                  compute(args.directory / f"{p}-ncu.csv", p)])
