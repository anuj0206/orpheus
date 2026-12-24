"""Audit M8.2 locally and publish aggregate results only."""
from collections import Counter
from pathlib import Path
import argparse
import json
import sys

from m8_summary import COMMON, STAGES, dist, files
from m8_systems import analyze

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch3 import IDS, OUT, START
from score3 import KINDS, midi_events, score
from score2 import match
from m7_score import evaluate, prediction, row as file_result

ROOT = Path("build/m82")
LAGS = (100, 150)


def read(key):
    info, *rows = map(json.loads, (ROOT / f"{key}.jsonl").read_text().splitlines())
    assert info["precision"] == "int8" and info["policy"] == "full" and info["graphs"] == 6
    return info, rows


def cases(stage, rules, length):
    rows = []
    for lag in LAGS:
        _, data = read(f"{stage}-{lag}")
        assert Counter((r["id"], r["lookahead"], r["end"], r["rule"]) for r in data) == Counter(
            (str(i), lag, START+50*j, rule) for i in IDS for j in range(1, length+1) for rule in rules)
        for r in data:
            assert 0 <= r["complete"] <= len(r["tokens"]) <= r["steps"] <= r["scheduled"]
            assert r["scheduled"] == 4*r["polls"]
            if r["rule"] == "D":
                assert r["steps"] <= 16
            if r["limited"]:
                assert r["rule"] in "ABC" and r["stop"] == "budget"
                cutoff = r["end"] + (lag if r["rule"] == "B" else 0)
                tokens = r["tokens"][:r["complete"]]
                j = 0
                while j < len(tokens):
                    t = (tokens[j+1]-418)*10
                    j += 3 if tokens[j] < 261 else 2
                    if t >= cutoff:
                        assert r["steps"] == ((j+3)//4)*4 + (4 if r["rule"] == "C" else 0)
                        break
                else:
                    raise AssertionError("stopped without a complete crossing event")
        rows.extend(data)
    return rows


def events(r, start=0):
    """Preserve velocity, order and multiplicity, including pedal direction."""
    tokens = r["tokens"][:r["complete"]]
    out = []
    i = 0
    while i < len(tokens):
        op, tick = tokens[i:i+2]
        assert 133 <= op <= 390 and 418 <= tick < 2418
        t = (tick-418)*10
        kind = "on" if op < 261 else "off" if op < 389 else "pedal"
        pitch = op - dict(on=133, off=261, pedal=389)[kind]
        if kind == "on":
            assert 392 <= tokens[i+2] < 418
        if start <= t < r["end"]:
            out.append((kind, t, pitch, (tokens[i+2]-392)*5 if kind == "on" else 0))
        i += 3 if kind == "on" else 2
    return out


def key(r):
    return r["id"], r["lookahead"], r["end"]


def summary(group):
    return dict(n=len(group), wall_ms=dist(r["wall"] for r in group),
                within_50=sum(r["wall"] <= 50 for r in group),
                steps=sum(r["steps"] for r in group), scheduled=sum(r["scheduled"] for r in group),
                poll_stops=sum(r["limited"] for r in group),
                stops=Counter("cutoff" if r["limited"] else r["stop"] for r in group))


def compare(rows, rules, stage):
    baseline = {key(r): r for r in rows if r["rule"] == "R"}
    for lag in (None, *LAGS):
        for rule in rules:
            group = [r for r in rows if r["rule"] == rule and (not lag or r["lookahead"] == lag)]
            diffs = prior = unique = earlier_unique = 0
            lost, gained, total = Counter(), Counter(), Counter()
            earlier_lost, earlier_gained = Counter(), Counter()
            for r in group:
                ref = baseline[key(r)]
                assert r["prompt_tokens"] == ref["prompt_tokens"]
                assert r["steps"] <= ref["steps"]
                if r["steps"] == ref["steps"]:
                    assert r["tokens"] == ref["tokens"] and r["complete"] == ref["complete"]
                else:
                    assert r["stop"] == "budget" and (r["limited"] or rule == "D")
                    # Window stops can remove the last opener from the reference.
                    n = min(len(ref["tokens"]), len(r["tokens"]))
                    assert r["tokens"][:n] == ref["tokens"][:n]
                a, b = (events(row, r["end"]-50) for row in (ref,r))
                diffs += a != b
                full_ref, full_candidate = events(ref), events(r)
                prior += full_ref != full_candidate
                unique += set(a) != set(b)
                earlier_unique += set(full_ref) != set(full_candidate)
                earlier_lost.update(e[0] for e in set(full_ref)-set(full_candidate) if e[1] < r["end"]-50)
                earlier_gained.update(e[0] for e in set(full_candidate)-set(full_ref) if e[1] < r["end"]-50)
                total.update(e[0] for e in a)
                gained.update(e[0] for e in (Counter(b)-Counter(a)).elements())
                lost.update(e[0] for e in (Counter(a)-Counter(b)).elements())
            yield dict(stage=stage, rule=rule, lag=lag, **summary(group), changed=diffs,
                       changed_through_end=prior, distinct_changed=unique, distinct_changed_through_end=earlier_unique,
                       earlier_distinct_lost=earlier_lost, earlier_distinct_gained=earlier_gained,
                       reference=total, gained=gained, lost=lost)


def quality(rows, lag, end, labels):
    # Publication here means the usable interval has completed. Count queue
    # delay, lookahead and time between the labeled onset and its output bin.
    latencies = []
    counts = {k:Counter() for k in KINDS}
    for i in IDS:
        ref = labels[i]
        pred = {k: [] for k in KINDS}
        published = {}
        for r in rows:
            if r["id"] == str(i) and r["lookahead"] == lag:
                for kind, t, p, v in events(r, r["end"]-50):
                    pred[kind].append((t,p,v))
                    if "ready" in r:
                        published[t] = r["end"] + lag + r["ready"]
        for kind in KINDS:
            target = [e for e in ref[kind] if e[0] < end]
            scores = score(target, pred[kind])
            counts[kind].update({k:scores[k] for k in ("tp","fp","fn")})
            if kind == "on" and published:
                latencies.extend(published[b[0]]-a[0] for a,b in match(target, pred[kind]))
    for c in counts.values():
        c["f1"] = round(2*c["tp"]/(2*c["tp"]+c["fp"]+c["fn"]),6)
    if not latencies:
        return dict(labels=counts)
    return dict(labels=counts, matched_onset_ms=dist(latencies),
                delivered_250=sum(t<=250 for t in latencies))


def verify(rows, reference):
    for r in rows:
        ref = reference[key(r)]
        for field in ("prompt_tokens","tokens","complete","steps","stop","scheduled","limited"):
            assert r[field] == ref[field], (key(r),field)


def report(traces):
    header, _ = read('check-100')
    labels = {i:midi_events(OUT / f"{i}.mid") for i in IDS}
    yield dict(stage="device", **{k:header[k] for k in COMMON})
    first = cases("screen","RABCD",20)
    trials = cases("check","RA",60) + cases("frozen","BCD",60)
    for rule in "RABCD":
        verify([r for r in first if r["rule"] == rule],
               {key(r): r for r in trials if r["rule"] == rule})
    yield from compare(first, "RABCD", "screen")
    yield from compare(trials, "RABCD", "comparison")
    ref = [r for r in trials if r["rule"] == "R"]
    paired = {key(r): r for r in trials if r["rule"] == "A"}
    profile = cases("profile","A",60)
    paced = cases("paced","A",60)
    verify(paced, {key(r): r for r in profile})
    for low, high in ((0,128), (128,256), (256,512), (512,4096)):
        group = [r for r in profile if low < r["prompt_tokens"] <= high]
        if group:
            yield dict(stage="history", min_tokens=low+1, max_tokens=high, **summary(group),
                       prompt_ms=dist(r["stages"]["prompt"] for r in group))
    for lag in (None, *LAGS):
        rows = [r for r in profile if not lag or r["lookahead"] == lag]
        ready = [r for r in paced if not lag or r["lookahead"] == lag]
        yield dict(stage="pipeline", lag=lag, **summary(rows),
                   ready_ms=dist(r["wall"]+r["input"]+r["history"] for r in rows),
                   prompt_tokens=dist(r["prompt_tokens"] for r in rows),
                   changed_feedback=sum(events(r, r["end"]-50) !=
                                        events(paired[key(r)], r["end"]-50) for r in rows),
                   stages_ms={k: dist(r["stages"][k] for r in rows)
                              for k in (*STAGES,"decode","wall")},
                   decode_ms=dist(r["decode"] for r in rows),
                   prefill_ms=dist(r["prefill_total"] for r in rows))
        scored = quality(ready, lag, 13000, labels) if lag else {}
        yield dict(stage="paced", lag=lag, **summary(ready), **scored,
                   wait_ms=dist(r["wait"] for r in ready),
                   ready_ms=dist(r["ready"] for r in ready),
                   ready_within_50=sum(r["ready"] <= 50 for r in ready))
        if lag:
            yield dict(stage="unrestricted", lag=lag, **quality(ref,lag,13000,labels))
    # Offline controls use the selected ordered attention policy and real file I/O.
    info, batch = read("ordered-files")
    assert all(header[k] == info[k] for k in COMMON)
    selected = {i: prediction(file_result(i, "timeline")["events"]) for i in IDS}
    yield dict(stage="offline_labels", **evaluate(selected, labels, (START, 13000)))
    for marked in (False,True):
        yield dict(stage="offline", marked=marked, **files(batch,marked))
    if traces:
        for i in ("1159","951","87"):
            path = ROOT / f"trace-{i}"
            trial, = [r for r in profile if key(r) == (i,150,10050)]
            yield dict(stage="nsys", **analyze(path.with_suffix(".sqlite"), trial))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--driver", required=True)
    parser.add_argument("--power", required=True)
    parser.add_argument("--traces", action="store_true")
    args = vars(parser.parse_args())
    for row in report(args.pop("traces")):
        print(json.dumps(dict(args,**row),separators=(",",":")))
