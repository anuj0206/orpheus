"""Validate M5.4 attention and token selection experiments using raw files under build."""
import argparse
import json
from pathlib import Path

from summarize_attention import read, stats, windows


def collect(folder):
    modes = ("int8", "bf16")
    labels = {p.stem for p in (folder.parent / "m4-validation").glob("*.safetensors")}
    assert len(labels) == 12
    final = "ordered,ref,ordered,ordered,ordered,ordered,ordered"
    isolated = (folder / "isolated.txt").read_text().splitlines()[-1]
    counts = list(map(int, isolated.split()[-5:]))
    assert "36864 values" in isolated and counts[0] == 0
    yield dict(test="isolated", native_bf16_values=36864,
               changed=dict(zip(("ordered", "paired-dot", "warp-mass", "eight-stripes", "split"), counts)))
    ops = read(folder / "ops.jsonl")
    groups = sorted({(r["case"], r["bucket"], r["length"]) for r in ops})
    assert len(groups) == 21 and len(ops) == 21 * 2 * 12
    for kind, bucket, length in groups:
        times = {}
        for ordered in (False, True):
            sample = [r for r in ops if (r["case"], r["bucket"], r["length"], r["ordered"]) ==
                      (kind, bucket, length, ordered)]
            assert [r["round"] for r in sample] == list(range(12))
            times["ordered" if ordered else "ref"] = stats([r["us"] for r in sample])
        yield dict(test="operation", kind=kind, bucket=bucket, length=length, us=times)
    for mode in modes:
        controls = {mode + "-long-1", "1159", "534"}
        full = {r["window"]: r["steps"] for r in read(folder / f"{mode}-audit.jsonl")}
        fixed = {mode + "-" + k for k in ("long-1", "short-0", "silence-0")}
        for name in ("paired-dot", "warp-mass", "eight-stripes", "ordered"):
            corrected = name == "ordered"
            path = f"{mode}-audit" if corrected else f"{name}-{mode}"
            rows = read(folder / f"{path}.jsonl")
            expected = labels | fixed if corrected else controls
            assert len(rows) == len(expected) and {r["window"] for r in rows} == expected
            assert all(r["precision"] == mode and r["plan"] == final.replace("ordered", name) for r in rows)
            assert all(r["steps"] == full[r["window"]] > 0 for r in rows)
            if corrected:
                assert all(r["max_abs"] == 0 and r["rmse"] == 0 and not r["forks"]
                           and not r["cpu_gpu_differences"] for r in rows)
            for r in sorted(rows, key=lambda x: x["window"]):
                yield dict(test=name, precision=mode, window=r["window"], steps=r["steps"],
                           max_abs=r["max_abs"], rmse=r["rmse"], changed=len(r["forks"]),
                           same_top=sum(item["same_argmax"] for item in r["forks"]),
                           first=r["forks"][0]["step"] if r["forks"] else None)
        rows = read(folder / f"{mode}-windows.jsonl")
        trials = 36 if mode == "int8" else 12
        assert len(rows) == trials * 3 * 4
        assert all(r["precision"] == mode and r["match"] and r["equal_work"] for r in rows)
        assert {r["plan"] for r in rows} == {"ref", "ordered", final}
        summary = list(windows(rows))
        assert len(summary) == 12 and all(s["wall_ms"]["n"] == trials for s in summary)
        assert {(s["case"], s["fixed64"]) for s in summary} == {
            (case, fixed64) for case in ("short-0", "long-1") for fixed64 in (False, True)
        }
        for s in summary:
            if mode == "int8" and s["plan"] == final and not s["fixed64"]:
                assert s["median_gain_pct"] >= 5 and s["p95_gain_pct"] >= -2
            yield dict(test="timing", **s)


def selection(folder):
    upstream = read(folder / "upstream.jsonl")
    aria = {r["case"]: r for r in upstream}
    assert len(aria) == len(upstream) == 31
    seen = set()
    variants = ("serial", "serial_fma", "tree", "tree_fma")
    for group in ("int8", "bf16", "ties"):
        rows = read(folder / f"{group}-after.jsonl")
        expected = {"ties": 4096} if group == "ties" else {
            group + "-" + r["window"]: r["steps"] for r in read(folder / f"{group}-audit.jsonl")
        }
        assert len(rows) == len(expected) and {r["case"]: r["rows"] for r in rows} == expected
        for r in rows:
            key = r["case"]
            seen.add(key)
            assert aria[key]["rows"] == r["rows"] and r["cpu"] == r["misses"][3] == 0
        yield dict(test="selection", group=group, rows=sum(expected.values()),
                   mismatches_vs_gpu={**{n: sum(r["misses"][i] for r in rows) for i, n in enumerate(variants)},
                                      "cpu": sum(r["cpu"] for r in rows),
                                      "fp64": sum(r["double"] for r in rows),
                                      "aria": sum(aria[r["case"]]["different"] for r in rows)})
        for r in rows:
            key = r["case"]
            if r["examples"] or aria[key]["examples"]:
                yield dict(test="examples", **r, aria=aria[key])
    assert seen == set(aria)
    original, edited = read(folder / "branch.jsonl")
    step = original["step"]
    assert step == edited["step"] == 518
    assert aria["int8-87"]["step518"] == dict(native=original["choice"], aria=edited["choice"])
    assert all(original[k] == edited[k] for k in ("steps", "complete", "last", "stop"))
    a, b = original["tokens"], edited["tokens"]
    assert len(a) == len(b) == original["complete"]
    changed = [i for i in range(len(a)) if a[i] != b[i]]
    assert changed[0] == step and 392 <= a[step] < 418 and 392 <= b[step] < 418
    assert 133 <= a[step-2] <= 260 and 418 <= a[step-1] < 2418
    endings = changed[1:]
    assert all(261 <= a[i] < 389 and 418 <= a[i+1] < 2418 for i in endings)
    assert sorted((a[i], a[i+1]) for i in endings) == sorted((b[i], b[i+1]) for i in endings)
    yield dict(test="branch", case="int8-87", steps=original["steps"], stop=original["stop"],
               complete=original["complete"], pitch=a[step-2]-133, time_ms=(a[step-1]-418)*10,
               velocity_delta=5*(b[step]-a[step]),
               step=step, reordered_ending_slots=endings)


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run with assertions enabled to check the experiment results.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--selection", action="store_true", help="check CPU, GPU and upstream replay instead")
    args = parser.parse_args()
    for row in (selection if args.selection else collect)(args.directory):
        print(json.dumps(row, separators=(",", ":")))
