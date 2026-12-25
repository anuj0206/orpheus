"""Reduce local M8.4 logs. Do not publish prompts, generated tokens or audio."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path

from m8_summary import dist
from m82_score import IDS, OUT, START, key, midi_events, quality
from m83_score import differences

ROOT = Path("build/m84")
SHAPES = {"qkv": 2304, "output": 768, "expand": 3072, "contract": 768}
CLIPS = set(map(str, IDS))


def projection_trials(rows, config):
    choices = {}
    for op, width in SHAPES.items():
        group = [r for r in rows if r.get("op") == op]
        assert group[0]["kernel"] == "native" and len(group) > 1
        names = []
        for i, r in enumerate(group):
            assert r["index"] == i and r["workspace"] <= 32*1024*1024
            assert len(r["ms"]) == config["screen_repeats"] and all(t > 0 and math.isfinite(t) for t in r["ms"])
            if i:
                d = r["diff"]
                assert d["count"] == 6*1500*width and 0 <= d["changed"] <= d["count"]
                assert math.isfinite(d["rmse"]) and math.isfinite(d["max"])
            names.append(r["kernel"])
        choices[op] = names
    return choices


def first_updates(rows, config, choices):
    audits = [r for r in rows if r.get("stage") == "audit"]
    times = [r for r in rows if r.get("stage") == "timing"]
    trials = sorted(set(r["trial"] for r in audits))
    if config.get("paired"):
        assert set(trials) == {"native","exact","plain","alternate-qkv"}
    else:
        assert {"native","exact","plain","qkv"}.issubset(trials)
    base = {(r["id"], r["iteration"]):r for r in times if r["trial"] == "native"}
    for name in trials:
        a = [r for r in audits if r["trial"] == name]
        t = [r for r in times if r["trial"] == name]
        assert Counter(r["id"] for r in a) == Counter(CLIPS)
        assert Counter((r["id"],r["iteration"]) for r in t) == Counter(
            (i,j) for i in CLIPS for j in range(config["live_repeats"]))
        assert all(r["ids"] == a[0]["ids"] for r in a)
        if name != "lt-gelu":
            assert all(r["embedding"]["exact"] and r["tokens_same"] and r["published_same"]
                       for r in a), f"{name} failed the first-update parity check"
        selected = {op:choices[op][i] for op,i in zip(SHAPES,a[0]["ids"],strict=True)}
        stats = [r["embedding"] for r in a]
        count = sum(d["count"] for d in stats)
        assert count == len(CLIPS)*1500*768
        assert all(r[field] > 0 for r in t for field in ("blocks","wall","prefill"))
        def paired(field):
            return dist(base[r["id"],r["iteration"]][field] - r[field] for r in t)
        yield dict(stage="first", trial=name, selection=selected, samples=len(t), warmups=2,
                   wall_ms=dist(r["wall"] for r in t), blocks_ms=dist(r["blocks"] for r in t),
                   prefill_ms=dist(r["prefill"] for r in t), saved_blocks_ms=paired("blocks"),
                   saved_wall_ms=paired("wall"), exact_embeddings=sum(d["exact"] for d in stats),
                   changed=sum(d["changed"] for d in stats), count=count, max_abs=max(d["max"] for d in stats),
                   rmse=math.sqrt(sum(d["rmse"]**2*d["count"] for d in stats)/count),
                   changed_tokens=sum(not r["tokens_same"] for r in a),
                   changed_intervals=sum(not r["published_same"] for r in a))


def rolling(rows):
    labels = {i:midi_events(OUT / f"{i}.mid") for i in IDS}
    base = {key(r):r for r in rows if r["trial"]=="native"}
    assert {"native","exact"}.issubset(r["trial"] for r in rows)
    for trial in sorted(set(r["trial"] for r in rows)):
        group = [r for r in rows if r["trial"] == trial]
        assert Counter(key(r) for r in group) == Counter(
            (i,100,START+50*j) for i in CLIPS for j in range(1,61))
        for r in group:
            assert 0 <= r["complete"] <= len(r["tokens"]) <= r["steps"] <= r["scheduled"]
            assert r["scheduled"] % 4 == 0 and r["wall"] > 0
        if trial != "lt-gelu":
            assert all(all(r[field] == base[key(r)][field] for field in
                           ("tokens", "complete", "scheduled", "steps", "stop", "prompt_tokens"))
                       for r in group), "a tuned projection changed the native trajectory"
        saved = {i:dist(base[key(r)]["wall"]-r["wall"] for r in group if r["id"] == i)["median"]
                 for i in sorted(CLIPS)}
        times = sorted(r["wall"] for r in group)
        yield dict(stage="rolling",trial=trial,samples=len(group),median_saved_by_clip=saved,
                   wall_ms=dist(times), p99_ms=round(times[(99*len(times)-1)//100],4),
                   within_50=sum(t <= 50 for t in times),
                   late_with_native=sum(r["wall"] > 50 and base[key(r)]["wall"] > 50 for r in group),
                   paired_saved_ms=dist(base[key(r)]["wall"]-r["wall"] for r in group),
                   differences=differences(group,base), **quality(group,100,13000,labels))


def paired_effects(rows):
    assert {r["trial"] for r in rows} == {"native","plain","exact","alternate-qkv"}
    groups = {trial:{key(r):r["wall"] for r in rows if r["trial"] == trial}
              for trial in ("plain","exact","alternate-qkv")}
    for effect, before, after in (("qkv","alternate-qkv","plain"), ("fusion","plain","exact")):
        a, b = groups[before], groups[after]
        assert len(a) == 720 and a.keys() == b.keys()
        savings = [a[k]-b[k] for k in a]
        yield dict(stage="effect", effect=effect, before=before, after=after, samples=len(a),
                   paired_saved_ms=dist(savings), faster=sum(t > 0 for t in savings),
                   median_saved_by_clip={i:dist(a[k]-b[k] for k in a if k[0] == i)["median"]
                                         for i in sorted(CLIPS)})


def report(mode, *, control=False, paired=False):
    source = "without-cutlass" if control else "paired" if paired else mode
    config, *rows = map(json.loads, (ROOT/f"{source}.jsonl").read_text().splitlines())
    assert config["precision"] == mode and config["source"] in CLIPS
    choices = projection_trials(rows,config)
    config["cutlass"] = any(name.startswith("cutlass-") for name in choices["expand"])
    if control:
        assert mode == "int8" and not config["cutlass"], "rebuild without ORPHEUS_CUTLASS_INCLUDE"
    if paired:
        assert mode == "int8" and config["cutlass"]
        config["paired"] = True
    yield config
    for r in rows:
        if "op" in r:
            times = r.pop("ms")
            yield dict(stage="screen",**r,samples=len(times),warmups=3,gpu_ms=dist(times))
    yield from first_updates(rows,config,choices)
    if mode == "int8":
        updates = [r for r in rows if r.get("stage") == "rolling"]
        yield from rolling(updates)
        if paired:
            yield from paired_effects(updates)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    parser = argparse.ArgumentParser(description=__doc__)
    capture = parser.add_mutually_exclusive_group()
    capture.add_argument("--control",action="store_true",help="reduce the separate INT8 build without CUTLASS")
    capture.add_argument("--paired",action="store_true",help="reduce the fixed-configuration INT8 comparison")
    for arg in ("revision","driver","power"):
        parser.add_argument("--"+arg, required=True)
    args = vars(parser.parse_args())
    control = args.pop("control")
    paired = args.pop("paired")
    for mode in (("int8",) if control or paired else ("int8","bf16")):
        for result in report(mode,control=control,paired=paired):
            result.setdefault("precision",mode)
            print(json.dumps(dict(args,**result),separators=(",",":"),allow_nan=False))
