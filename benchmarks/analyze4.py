"""Turn Nsight Systems SQLite exports into checkable per-token summaries."""
from collections import defaultdict
import json
from pathlib import Path
import sqlite3
from statistics import median

ROOT = Path("build/experiment4")
OUT = Path("benchmarks/results4")
# Mapping checked against the generated batch-one Inductor .run calls and dimensions.
GROUP = {
    "MLP expansion": [16], "MLP contraction": [17, 21], "self QKV": [1],
    "self scores": [3], "self value reduction": [5, 6], "self softmax": [4],
    "cross query": [9], "cross scores": [10], "cross value reduction": [12, 13],
    "cross softmax": [11], "attention output projections": [7, 14, 20],
    "vocabulary projection": [22], "cache write": [2],
    "norm and residual fusions": [0, 8, 15, 18, 19], "graph argmax": [23],
}


def union(spans):
    total = edge = 0
    for a, b in sorted(spans):
        total += max(0, b-max(edge, a))
        edge = max(b, edge)
    return total


def analyze(name):
    db = sqlite3.connect(f"file:{ROOT}/{name}.sqlite?mode=ro", uri=True)
    def records(table, extra="", join=""):
        return list(db.execute(f"SELECT start,end{extra} FROM CUPTI_ACTIVITY_KIND_{table} {join}"))

    nv = list(db.execute("SELECT start,end,text FROM NVTX_EVENTS WHERE end IS NOT NULL ORDER BY start"))
    iters = [(a,b) for a,b,t in nv if t=="iteration"]
    n = len(iters)
    assert n == 64
    lo, hi = iters[0][0], iters[-1][1]
    unit = n*1e6
    node = name.endswith("node")
    kernels = records("KERNEL", ",graphId,value", "JOIN StringIds ON demangledName=id")
    graphs = [] if node else records("GRAPH_TRACE")
    copies = records("MEMCPY", ",copyKind,bytes")
    api = records("RUNTIME", ",value", "JOIN StringIds ON nameId=id")
    # Include completion of the final position upload enqueued just before the hook.
    hi, = [b for a,b,t in api if a>=hi and t.startswith("cudaDeviceSynchronize")]
    spans = graphs + [(a,b) for a,b,*_ in kernels+copies]
    assert all(lo <= a <= b <= hi for a,b in spans)
    busy = union(spans)
    sync = [(a,b) for a,b,t in api if lo <= a < hi and t.startswith("cudaStreamSynchronize")]
    overlap = busy + union(sync) - union(spans+sync)
    names, groups, runtime, scopes, transfers = [defaultdict(list) for _ in range(5)]
    for a,b,g,k in kernels:
        if g:
            suffix = int(k.split("_")[-1])
            assert k.startswith("triton_")
            group, = [key for key, indices in GROUP.items() if suffix in indices]
            groups[group].append(b-a)
            names[k].append(b-a)
    assert (sum(map(len,names.values())) == 111*n and len(names)==24) if node else len(graphs)==n
    for a,b,t in api:
        if lo <= a < hi:
            runtime[t].append(b-a)
    for a,b,t in nv:
        scopes[t].append(b-a)
    waits = defaultdict(list)
    for a,b in sync:
        label = next((t for left,right,t in nv if t!="iteration" and left <= a < right), None)
        if not label:
            label = "after "+max((right,t) for left,right,t in nv if t!="iteration" and right<=a)[1]
        waits[label].append(b-a)
    for a,b,kind,size in copies:
        transfers[f"{kind}:{size}"].append(b-a)
    def stats(items):
        return {k:dict(calls=len(v)/n, ms=sum(v)/unit)
                for k,v in sorted(items.items(), key=lambda item:-sum(item[1]))}
    assert sum(len(v) for k,v in runtime.items() if k.startswith("cudaGraphLaunch")) == n
    db.close()
    return dict(steps=n, wall_ms=(hi-lo)/unit, gpu_busy_ms=busy/unit,
                no_gpu_activity_ms=(hi-lo-busy)/unit, sync_ms=union(sync)/unit,
                sync_overlapping_gpu_ms=overlap/unit, graph_envelope_ms=union(graphs)/unit,
                graph_kernels_ms=sum(map(sum,names.values()))/unit,
                other_kernels_ms=sum(b-a for a,b,g,_ in kernels if not g)/unit,
                non_graph_launch_count=sum(not g for a,b,g,k in kernels)/n,
                gpu_groups=stats(groups), graph_kernels=stats(names),
                host_api=stats(runtime), host_ranges=stats(scopes), sync_by_phase=stats(waits),
                copies=stats(transfers))


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    for name in ("long-1-node", "long-1-graph", "short-0-node"):
        summary = analyze(name)
        print(name, {k:round(v,4) for k,v in summary.items() if not isinstance(v,dict)})
        (OUT/f"{name}.json").write_text(json.dumps(summary, indent=2)+"\n")
    for name in ("long-1", "short-0"):
        window = json.loads((ROOT/f"{name}.json").read_text())
        replay = json.loads((ROOT/f"{name}-replay.json").read_text())
        for k, times in replay["ms_per_token"].items():
            assert len(times)==9 and median(times)==replay["median_ms"][k]
        print(name, median(window["window_ms"]), replay["median_ms"])
        result = dict(window=window, replay=replay)
        smaller = ROOT/f"{name}-1024-replay.json"
        if smaller.exists():
            control = json.loads(smaller.read_text())
            assert all(control[k] == replay[k] for k in ("steps", "prompt", "first", "fixture"))
            assert all(len(v)==9 and median(v)==control["median_ms"][k]
                       for k,v in control["ms_per_token"].items())
            result["cache_1024"] = control
            print("1024 slots", control["median_ms"])
        (OUT/f"{name}.json").write_text(json.dumps(result, indent=2)+"\n")
