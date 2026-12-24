"""Inspect the INT8 GEMV calls in four repeated Full C2 windows on M5.4."""
import argparse
import csv
from itertools import groupby
import json
from pathlib import Path
import sqlite3

from analyze_decoder import plan


# Output rows, input width and activation bytes. All three use groups of 128.
SHAPES = {"qkv": (2304, 768, 4), "mlp_up": (3072, 768, 4), "mlp_down": (768, 3072, 2)}


def schedule(long):
    for op, role in plan("int8", 1):
        if role == "cross_attention" or (long and role == "self_attention"):
            yield "score_kernel", role
            yield "finish_kernel", role
        else:
            yield "kernel" if op == "blas" else op + "_kernel", role


def trace(path, choices):
    # First six graph replays initialize the buckets. Choice zero is prefill.
    # The CLI polls every four choices, so the last poll may overshoot.
    scheduled = (choices + 3) // 4 * 4 - 1
    useful = choices - 1
    expected = list(schedule(path.stem == "long-1"))
    db = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
    kernels = db.execute("""
        SELECT correlationId, value, gridX, blockX, end-start
        FROM CUPTI_ACTIVITY_KIND_KERNEL JOIN StringIds ON shortName=id
        WHERE graphId > 0 ORDER BY start
    """)
    launches = groupby(kernels, key=lambda r: r[0])
    for bucket in range(6):
        _, warm = next(launches)
        assert [r[1] for r in warm] == [name for name, _ in schedule(bucket > 0)]
    for request in range(4):
        totals = dict.fromkeys(SHAPES, 0)
        elapsed = 0
        for step in range(scheduled):
            _, nodes = next(launches)
            for (_, name, grid, block, ns), (target, role) in zip(nodes, expected, strict=True):
                assert name == target and ns > 0, (name, target, step)
                if role in SHAPES:
                    assert grid * 4 == SHAPES[role][0] and block == 128
                    if step < useful:
                        totals[role] += ns
                if step < useful:
                    elapsed += ns
        if request:  # discard one complete request as warmup
            yield dict(case=path.stem, request=request, useful_steps=useful, kernel_ms=elapsed/1e6,
                       gemv_pct=round(100*sum(totals.values())/elapsed, 3),
                       call_us={k: round(v/(6000*useful), 4) for k, v in totals.items()},
                       window_ms={k: v/1e6 for k, v in totals.items()})
    assert next(launches, None) is None
    db.close()


def counters(path):
    with path.open() as file:
        rows = csv.DictReader(line for line in file if line.startswith('"'))
        units = next(rows)
        assert units["dram__bytes_read.sum"] == "byte"
        for i, row in enumerate(rows):
            def get(key):
                return float(row[key].replace(",", ""))
            role = tuple(SHAPES)[i % 3]
            height, width, element = SHAPES[role]
            groups = height * width // 128
            assert "gemv_kernel" in row["Kernel Name"]
            assert get("launch__grid_size") == height // 4 and get("launch__block_size") == 128
            loads = {}
            if path.stem == "layers":
                # Each warp issues four weight loads, four activation loads and
                # one uniform scale load per group. One sector covers 32 bytes.
                loads["load_requests"] = int(get("l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum"))
                loads["load_sectors"] = int(get("l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum"))
                assert loads["load_requests"] == groups * 9
                assert loads["load_sectors"] == groups * (5 + 4 * element)
            yield dict(capture=path.stem, layer=i//3, role=role,
                       dram_read_bytes=int(get("dram__bytes_read.sum")),
                       sm_mhz=round(get("sm__cycles_elapsed.avg.per_second")/1e6),
                       mem_mhz=round(get("dram__cycles_elapsed.avg.per_second")/1e6),
                       dram_pct=get("dram__throughput.avg.pct_of_peak_sustained_elapsed"),
                       occupancy_pct=get("sm__warps_active.avg.pct_of_peak_sustained_active"),
                       long_stall_pct=get("smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct"),
                       **loads)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    folder = parser.parse_args().directory
    if not __debug__:
        raise SystemExit("Enable Python assertions to validate captures.")
    output = []
    check = [json.loads(line) for line in (folder / "check.jsonl").read_text().splitlines()]
    for r, (case, steps) in zip(check, (("short-0", 85), ("long-1", 499)), strict=True):
        assert r["window"] == "int8-" + case and r["precision"] == "int8" and r["steps"] == steps
        output.extend(trace(folder / (case + ".sqlite"), steps))
    for capture, count in (("clock-check", 9), ("layers", 18)):
        assert json.loads((folder / (capture + ".log")).read_text()) == check[1]
        rows = list(counters(folder / (capture + ".csv")))
        assert len(rows) == count
        output.extend(rows)
    for row in output:
        print(json.dumps(row, separators=(",", ":")))
