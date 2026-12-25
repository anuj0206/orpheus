"""Audit M8.3. Keep recordings, individual token sequences and event data local."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path

from m82_score import IDS, OUT, START, events, key, midi_events, quality, summary, verify
from m8_summary import COMMON, dist, files

ROOT = Path("build/m83")
MODES = dict(R="reference", O="ordered", T="tensor", C="compensated")
SHAPES = (2, 16, 64, 128, 256, 475, 512, 548, 1024, 2048, 4096)
LAG, STEPS = 100, 60


def read(name):
    return list(map(json.loads, (ROOT / f"{name}.jsonl").read_text().splitlines()))


def check_metadata(header, precision):
    assert header["precision"] == precision and header["policy"] == "full" and header["graphs"] == 6
    return {k: header[k] for k in COMMON}


def kernels(rows, samples, **meta):
    # Repeat timing, never multiply the number of checked values by the repeats.
    assert all(r["ms"] > 0 and math.isfinite(r["ms"]) for r in rows)
    assert Counter((r["kernel"], r["iteration"]) for r in rows) == Counter({
        (name, j): len(rows)//(samples*4) for name in MODES.values() for j in range(samples)})
    for name in MODES.values():
        batch = [r for r in rows if r["kernel"] == name]
        pairs = [r["native"] for r in batch if r["iteration"] == 0]
        assert all(r["native"]["count"] == r["rows"]*768 for r in batch if not r["iteration"])
        n = sum(p["count"] for p in pairs)
        changed = sum(p["changed"] for p in pairs)
        if name in ("reference", "ordered"):
            assert changed == 0
        yield dict(**meta, kernel=name, samples=len(batch), warmups=3,
                   gpu_ms=dist(r["ms"] for r in batch), changed=changed, count=n,
                   max_abs=max(p["max"] for p in pairs),
                   rmse=math.sqrt(sum(p["rmse"]**2*p["count"] for p in pairs)/n))


def updates(rows):
    assert Counter(key(r) for r in rows) == Counter(
        (str(i), LAG, START+50*j) for i in IDS for j in range(1, STEPS+1))
    for r in rows:
        assert r["rule"] == "A" and 0 <= r["complete"] <= len(r["tokens"]) <= r["steps"] <= r["scheduled"]
        assert r["scheduled"] == 4*r["polls"] and r["wall"] > 0
    return {key(r): r for r in rows}


def published(r):
    return events(r, r["end"]-50)


def differences(batch, baseline):
    changes = Counter()
    clips, first = Counter(), Counter()
    for r in batch:
        ref = baseline[key(r)]
        a, b = published(ref), published(r)
        if a != b:
            clips[r["id"]] += 1
        if r["tokens"] != ref["tokens"]:
            for x, y in zip(ref["tokens"], r["tokens"]):
                if x != y:
                    first["time" if min(x,y) >= 418 else "other"] += 1
                    break
            else:
                first["length"] += 1
        changes["tokens"] += r["tokens"] != ref["tokens"]
        changes["completion"] += (r["complete"], r["stop"]) != (ref["complete"], ref["stop"])
        changes["intervals"] += a != b
        changes["order_only"] += a != b and Counter(a) == Counter(b)
        changes["note_starts_or_times"] += (Counter(e[1:3] for e in a if e[0] == "on") !=
                                             Counter(e[1:3] for e in b if e[0] == "on"))
        for kind in ("on", "off", "pedal"):
            changes[kind] += Counter(e for e in a if e[0] == kind) != Counter(e for e in b if e[0] == kind)
    return dict(**changes, first_token_difference=first, changed_by_clip=clips)


def report():
    labels = {i: midi_events(OUT / f"{i}.mid") for i in IDS}
    for precision in ("int8", "bf16"):
        header, *rows = read(f"live-{precision}")
        meta = check_metadata(header, precision)
        yield dict(stage="device", **meta)
        assert len(rows) == 4*len(IDS)*STEPS
        reference = updates([r for r in rows if r["kernel"] == "R"])
        for k, name in MODES.items():
            batch = [r for r in rows if r["kernel"] == k]
            paired = updates(batch)
            assert all(r["prompt_tokens"] == reference[key(r)]["prompt_tokens"] for r in batch)
            if k == "O":
                verify(batch, reference)
            for low, high in ((0,4096),(0,128),(128,256),(256,512),(512,4096)):
                group = [r for r in batch if low < r["prompt_tokens"] <= high]
                if not group:
                    continue
                yield dict(stage="live", precision=precision, kernel=name,
                           min_tokens=low+1, max_tokens=high, warmups=3, **summary(group),
                           prefill_ms=dist(r["prefill_total"] for r in group),
                           paired_saved_ms=dist(reference[key(r)]["wall"]-r["wall"] for r in group))
            for history in ("reference", "own"):
                if history == "own":
                    if k in "RO":
                        continue  # Ordered is identical under feedback by induction.
                    h, *batch = read(f"feedback-{precision}-{k}")
                    assert check_metadata(h,precision) == meta
                    feedback = updates(batch)
                    # Inputs remain identical until this kernel first publishes a different interval.
                    for i in IDS:
                        for j in range(1,STEPS+1):
                            index = str(i), LAG, START+50*j
                            verify([feedback[index]], paired)
                            if published(paired[index]) != published(reference[index]):
                                break
                yield dict(stage="accuracy", precision=precision, kernel=name, history=history,
                           differences=differences(batch,reference),
                           **quality(batch, LAG, START+STEPS*50, labels))
        replay = read(f"kernel-{precision}")
        assert all(r["precision"] == precision and
                   r["rows"] == reference[(r["id"],LAG,START+50)]["prompt_tokens"] for r in replay)
        assert Counter((r["id"], r["layer"], r["kernel"], r["iteration"]) for r in replay) == Counter(
            (str(i), l, mode, j) for i in IDS for l in range(6) for mode in MODES.values() for j in range(8))
        yield from kernels(replay, 8, stage="replay", precision=precision)
        # A separate CPU check must have seen exactly the timed replay's inputs
        # and outputs. Exclude its samples from all timing statistics.
        audit = read(f"audit-{precision}")
        def identity(r):
            return r["id"], r["layer"], r["kernel"]
        expected = {identity(r):r["native"] for r in replay if not r["iteration"]}
        assert len(audit) == len(expected)
        assert {identity(r):r["native"] for r in audit} == expected
        for name in MODES.values():
            stats = [r["fp64"] for r in audit if r["kernel"] == name]
            n = sum(r["count"] for r in stats)
            yield dict(stage="fp64", precision=precision, kernel=name, count=n,
                       over=sum(r["over"] for r in stats), max_abs=max(r["max"] for r in stats),
                       rmse=math.sqrt(sum(r["square"] for r in stats)/n))
    sweep = read("shapes")
    assert len(sweep) == len(SHAPES)*4*20
    for n in SHAPES:
        batch = [r for r in sweep if r["rows"] == n]
        assert len(batch) == 4*20
        yield from kernels(batch, 20, stage="shape", prompt_tokens=n, launches=batch[0]["launches"])
    for action, kernel in (("ordered-files","reference"),("ordered-self-files","ordered")):
        h, *batch = read(action)
        check_metadata(h,"int8")
        for marked in (False, True):
            yield dict(stage="offline", precision="int8", kernel=kernel, marked=marked, **files(batch,marked))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("revision", "driver", "power"):
        parser.add_argument("--"+arg, required=True)
    args = vars(parser.parse_args())
    for row in report():
        print(json.dumps(dict(args,**row),separators=(",",":")))
