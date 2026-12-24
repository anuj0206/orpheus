"""Account for kernels, transfers and host overlap in a single warm M8 window."""
from collections import Counter
from itertools import groupby
import json
from pathlib import Path
import sqlite3

from analyze_decoder import AUDIO, plan

ROOT = Path("build/m8")


def covered(intervals):
    end = span = 0
    for a, b in sorted(intervals):
        assert b >= a
        span += max(0, b-max(a, end))
        end = max(b, end)
    return span


def rounded(stats):
    return {k: round(v/1e6, 6) for k, v in stats.items()}


def role_map(prompt):
    # Opaque cuBLAS names depend on shape. Validate every other launch by name.
    for _ in range(2):
        yield from (("frame", "frontend.frame"), ("fft", "frontend.fft"),
                    ("power", "frontend.power"), ("cast", "frontend.cast"), ("blas", "frontend.mel"))
    for op in ("log", "floor", "normalize"):
        yield op, "frontend.normalize"
    for _ in range(2):
        for op in ("pack", "blas", "bias", "gelu"):
            yield op, "conv." + op
    yield "add", "encoder.position"
    for _ in range(6):
        for op in ("norm", "cast", "blas", "blas", "blas", "store", "attention", "blas",
                   "add", "norm", "cast", "blas", "gelu", "blas", "add"):
            yield op, "encoder." + op
    yield "norm", "encoder.norm"
    for op, _ in AUDIO:
        yield op, "cross_kv." + op
    for op, role in plan("int8", prompt):
        yield op, "prompt." + (role if op == "attention" else op)


def graph_roles(split_self):
    for op, role in plan("int8", 1):
        if role == "cross_attention" or (role == "self_attention" and split_self):
            yield "score", "decode." + role
            yield "finish", "decode." + role
        elif op == "gemv":
            yield op, "decode.gemv_" + role
        else:
            yield op, "decode." + (role if op in ("blas", "attention") else op)


def analyze(path, compensated_update=None):
    key = path.stem.removeprefix("trace-")
    field = "prefix16" if key.startswith("prefix-") else "windows"
    if compensated_update is None:
        recorded = [r for r in map(json.loads, (ROOT / (field+".jsonl")).read_text().splitlines())
                    if r.get("case") == key]
    else:
        # The Windows profiler can consume the child process stdout. As for
        # M8.0, independently verify the measured schedule against the trace.
        recorded = [dict(compensated_update, live=True)]
    first = recorded[0]
    assert all((x["steps"], x["scheduled"], x["polls"]) ==
               (first["steps"], first["scheduled"], first["polls"]) for x in recorded)
    db = sqlite3.connect(path.resolve().as_uri()+"?mode=ro", uri=True)
    (start, end), = db.execute("SELECT start,end FROM NVTX_EVENTS WHERE text='orpheus.window'")
    kernels = db.execute("""SELECT start,end,value,gridX,graphId,correlationId
        FROM CUPTI_ACTIVITY_KIND_KERNEL JOIN StringIds ON id=shortName ORDER BY start""").fetchall()
    copies = db.execute("""SELECT start,end,copyKind,bytes FROM CUPTI_ACTIVITY_KIND_MEMCPY
                            ORDER BY start""").fetchall()
    memset = []
    if db.execute("SELECT 1 FROM sqlite_master WHERE name='CUPTI_ACTIVITY_KIND_MEMSET'").fetchone():
        memset = db.execute("SELECT start,end FROM CUPTI_ACTIVITY_KIND_MEMSET").fetchall()
    api = db.execute("""SELECT start,end,value FROM CUPTI_ACTIVITY_KIND_RUNTIME JOIN StringIds ON id=nameId
                         WHERE start>=? AND end<=? ORDER BY start""", (start, end)).fetchall()
    db.close()
    assert copies[1][3] == 4 * first["prompt_tokens"]
    assert copies[2][3] == 480000*4 and copies[3][3] == 1500*768*4
    assert len(copies) == 4 + first["polls"] * (2 if first["live"] else 1) + int(not first["live"])
    stats, counts, transfer, api_stats = Counter(), Counter(), Counter(), Counter()
    overshoot = 0

    def tally(rows, roles):
        for (_, _, name, grid, _, _), (op, role) in zip(rows, roles, strict=True):
            if compensated_update is not None and role in ("encoder.attention", "prompt.cross_attention"):
                assert name == "tensor_attention", (name, role)
                rows_in = 1500 if role == "encoder.attention" else first["prompt_tokens"]
                assert grid == (rows_in+63)//64
                yield role
                continue
            if op == "blas":
                assert "gemm" in name or name in ("kernel", "Kernel2"), (name, role)
            elif op == "fft":
                assert "fft" in name
            else:
                assert name == op+"_kernel", (name, role)
            if role == "encoder.attention":
                assert grid == 1500
            if role in ("prompt.self_attention", "prompt.cross_attention"):
                assert grid == first["prompt_tokens"]
            yield role

    pre = [r for r in kernels if not r[4]]
    roles = list(tally(pre, role_map(first["prompt_tokens"])))
    assert kernels[:len(pre)] == pre
    steps = groupby(kernels[len(pre):], key=lambda r: r[-1])
    n = 0
    for n, (_, group) in enumerate(steps, 1):
        rows = list(group)
        split = first["prompt_tokens"] + n > 128
        roles.extend(tally(rows, graph_roles(split)))
        if n >= first["steps"]:
            overshoot += sum(b-a for a, b, *_ in rows)
    assert n == first["scheduled"] - 1
    for (a, b, *_), role in zip(kernels, roles, strict=True):
        stats[role] += b-a
        counts[role] += 1
    for a, b, kind, _ in copies:
        transfer[{1:"upload", 2:"download", 8:"device"}[kind]] += b-a
    for a, b, name in api:
        api_stats[name.split("_v")[0]] += b-a
    gpu = [(a,b) for a,b,*_ in kernels + copies] + memset
    assert min(a for a,b in gpu) >= start and max(b for a,b in gpu) <= end
    # CUPTI ranges can overlap slightly, even on one stream. Count their union once.
    activity_overlap = sum(stats.values()) + sum(transfer.values()) + covered(memset) - covered(gpu)
    host = [(a,b) for a,b,_ in api]
    assert covered(host) == sum(api_stats.values())
    overlap = covered(gpu) + covered(host) - covered(gpu+host)
    return dict(case=key, steps=first["steps"], scheduled=first["scheduled"],
                wall_ms=(end-start)/1e6, gpu_busy_ms=covered(gpu)/1e6, gpu_overlap_ns=activity_overlap,
                gpu_gap_ms=(end-start-covered(gpu))/1e6, api_gpu_overlap_ms=overlap/1e6,
                kernels_ms=rounded(stats), kernel_count=dict(counts), transfers_ms=rounded(transfer),
                memset_ms=covered(memset)/1e6, host_api_ms=rounded(api_stats),
                host_other_ms=(end-start-covered(host))/1e6, extra_scheduled_kernel_ms=overshoot/1e6)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    for case in ("short-0", "long-1", "prefix-1159-100"):
        print(json.dumps(analyze(ROOT / f"trace-{case}.sqlite"), separators=(",", ":")))
