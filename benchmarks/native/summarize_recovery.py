"""Audit M7 budget retries against M6 and the local aligned validation labels."""
import argparse
from collections import Counter
import json
from math import ceil
from pathlib import Path
from statistics import median
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch3 import IDS, OUT, START, END
from score2 import match
from score3 import KINDS, midi_events
from verify3 import assignment


def events(tokens):
    result = {k: [] for k in KINDS}
    i = 0
    while i < len(tokens):
        op, tick = tokens[i:i+2]
        assert 133 <= op <= 390 and 418 <= tick < 2418
        t = 10 * (tick - 418)
        i += 2
        if op <= 260:
            assert 392 <= tokens[i] < 418
            result["on"].append((t, op-133, (tokens[i]-392)*5))
            i += 1
        elif op <= 388:
            result["off"].append((t, op-261, 0))
        else:
            result["pedal"].append((t, op-389, 0))
    return result


def summary(values):
    values = sorted(values)
    return [round(median(values), 3), round(values[ceil(.95*len(values))-1], 3)]


def score(group, labels, baseline):
    counts = Counter()
    details = {}
    changed_windows = Counter()
    for row in group:
        key = int(row["window"])
        full = baseline[key]
        assert row["reference"] == full["tokens"] and row["d_complete"]
        assert row["C"]["stop"] == full["stop"] and row["C"]["steps"] == full["steps"]
        assert row["d_exact"] == (row["reference"] == row["recovered"] and
                                 row["D"]["stop"] == full["stop"])
        assert row["recovered"][:row["kept"]] == row["reference"][:row["kept"]]
        events(row["reference"][:row["kept"]])
        before = events(row["reference"][:full["complete"]])
        after = events(row["recovered"][:row["usable"]])
        changed = {}
        for kind in KINDS:
            if Counter(before[kind]) != Counter(after[kind]):
                changed[kind] = [sum((Counter(a)-Counter(b)).values())
                                 for a, b in ((before[kind], after[kind]), (after[kind], before[kind]))]
                changed_windows[kind] += 1
            if kind == "on":
                attacks = [Counter((t, p) for t, p, _ in x[kind]) for x in (before, after)]
                velocities = [Counter((p, v) for _, p, v in x[kind]) for x in (before, after)]
                changed_windows["attack_time_or_pitch"] += attacks[0] != attacks[1]
                changed_windows["attack_velocity_or_pitch"] += velocities[0] != velocities[1]
            truth = labels[key][kind]
            matched = []
            for strategy, output in (("C", before), ("D", after)):
                pred = [e for e in output[kind] if START <= e[0] < END]
                pairs = match(truth, pred)
                assert len(pairs) == assignment(truth, pred)[0]
                matched.append(Counter(a for a, _ in pairs))
                counts[strategy, kind, "tp"] += len(pairs)
                counts[strategy, kind, "total"] += len(pred) + len(truth)
                if kind == "on":
                    counts[strategy, "velocity"] += sum(abs(a[2]-b[2]) for a, b in pairs)
                    counts[strategy, "duplicates"] += len(pred) - len({(t, p) for t, p, _ in pred})
            counts[kind, "lost"] += sum((matched[0]-matched[1]).values())
            counts[kind, "gained"] += sum((matched[1]-matched[0]).values())
        if changed:
            details[key] = changed
    result = {"same_event_multiset": len(group)-len(details),
              "windows_with_changes": dict(changed_windows), "changed_events_removed_added": details,
              "label_matches_lost_gained": {k: [counts[k, "lost"], counts[k, "gained"]] for k in KINDS}}
    for s in ("C", "D"):
        result[s] = {k+"_f1": round(2*counts[s, k, "tp"]/counts[s, k, "total"], 6) for k in KINDS}
        result[s].update(velocity_mae=round(counts[s, "velocity"]/counts[s, "on", "tp"], 5),
                         duplicate_attacks=counts[s, "duplicates"])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    for field in ("revision", "driver", "power"):
        parser.add_argument("--"+field, required=True)
    args = parser.parse_args()
    if not __debug__:
        parser.error("verification requires assertions")
    meta, *rows = map(json.loads, args.path.read_text(encoding="utf-8-sig").splitlines())
    assert meta["silence_stop"] == "repetition"
    prior = Path("build/m6/results") / (meta["mode"] + ".jsonl")
    baseline = {int(x["window"]): x for x in map(json.loads, prior.read_text(encoding="utf-8-sig").splitlines())}
    labels = {i: midi_events(OUT / f"{i}.mid") for i in IDS}
    assert sum(len(x["on"]) for x in labels.values()) == 1035
    assert len(rows) == len(IDS)*3*meta["repeats"]
    for cut in (25, 50, 75):
        group = [x for x in rows if x["cut_pct"] == cut]
        controls = [x for x in group if x["repeat"] == 0]
        for key in IDS:
            samples = [x for x in group if int(x["window"]) == key]
            assert [x["repeat"] for x in samples] == list(range(meta["repeats"]))
            first = samples[0]
            for x in samples:
                assert x["initial"]["stop"] == "budget" and x["initial"]["steps"] == x["cut"]
                assert x["D"]["stop"] == first["D"]["stop"] and x["d_complete"]
                assert x.get("recovered", first["reference"]) == first["recovered"]
                assert x["d_exact"] == first["d_exact"] and x["kept"] == first["kept"]
        output = dict(meta, revision=args.revision, driver=args.driver, power=args.power, cut_pct=cut,
                      pairs=len(group), windows=len(controls), exact=sum(x["d_exact"] for x in controls),
                      d_faster=sum(x["D"]["wall_ms"] < x["C"]["wall_ms"] for x in group),
                      partial_events=sum(x["cut"] > x["kept"] for x in controls),
                      quality=score(controls, labels, baseline))
        for s in ("C", "D"):
            timings = {k: summary(x[s][k] for x in group) for k in ("wall_ms", "audio_prefill_ms", "decode_ms")}
            timings["total_ms"] = summary(x["initial"]["wall_ms"]+x[s]["wall_ms"] for x in group)
            output[s+"_median_p95"] = timings
        output["paired_retry_saving_pct"] = round(100*median(
            1-x["D"]["wall_ms"]/x["C"]["wall_ms"] for x in group), 2)
        output["paired_total_saving_pct"] = round(100*median(
            (x["C"]["wall_ms"]-x["D"]["wall_ms"])/(x["initial"]["wall_ms"]+x["C"]["wall_ms"])
            for x in group), 2)
        print(json.dumps(output, separators=(",", ":")))


if __name__ == "__main__":
    main()
