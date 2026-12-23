"""CPU-only event scoring and per-recording paired comparisons."""
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean

import mido
from ariautils.midi import MidiDict

from fetch3 import OUT, GROUPS, START, END, DELAYS
from score2 import score

KINDS = ("on", "off", "pedal")


def midi_events(path):
    events = {k: [] for k in KINDS}
    t = 0
    down = False
    for m in mido.MidiFile(path):
        t += 1000*m.time
        if t >= END:
            break
        if m.type in ("note_on", "note_off"):
            kind = "on" if m.type == "note_on" and m.velocity else "off"
            key, vel = m.note, m.velocity if kind == "on" else 0
        elif m.type == "control_change" and m.control == 64 and down != (m.value >= 64):
            down = m.value >= 64
            kind, key, vel = "pedal", int(down), 0
        else:
            continue
        if t >= START:
            events[kind].append((round(t, 4), key, vel))
    events["key"] = events["off"]
    events["off"] = []
    midi = MidiDict.from_midi(path).resolve_pedal()
    for note in midi.note_msgs:
        end = midi.tick_to_ms(note["data"]["end"])
        if START <= end < END:
            events["off"].append((end, note["data"]["pitch"], 0))
    return events


def stitch(runs, width, shift, delay):
    # Shifted 250 ms trials keep the same score interval with partial edge bins.
    left = START
    result = {k: [] for k in KINDS}
    failures = 0
    for right in [*range(START + (shift or width), END, width), END]:
        row = runs[str(right + delay)]
        failures += row["stop"] == "limit"
        for k in KINDS:
            result[k].extend(n for n in row[k] if left <= n[0] < right)
        left = right
    return result, failures


def metrics(ref, pred, failures):
    out = dict(capped_bins=failures)
    out["duplicate_attacks"] = len(pred["on"]) - len({(t, p) for t, p, _ in pred["on"]})
    for kind in (*KINDS, "key"):
        s = score(ref[kind], pred["off" if kind == "key" else kind])
        for key in ("tp", "fp", "fn", "precision", "recall", "f1"):
            out[f"{kind}_{key}"] = s[key]
        out[kind+"_mae_ms"] = s["onset_mae_ms"]
        if kind == "on":
            out["velocity_mae"] = s["velocity_mae"]
    return out


def aggregate(rows):
    result = {}
    for k in (*KINDS, "key"):
        tp, fp, fn = [sum(r[k+"_"+key] for r in rows) for key in ("tp", "fp", "fn")]
        result[k+"_f1"] = 2*tp/(2*tp+fp+fn) if tp+fp+fn else None
        result[k+"_tp"] = tp
        result[k+"_fp"] = fp
        result[k+"_fn"] = fn
        result[k+"_mae_ms"] = sum((r[k+"_mae_ms"] or 0)*r[k+"_tp"] for r in rows)/tp if tp else None
    result["velocity_mae"] = sum((r["velocity_mae"] or 0)*r["on_tp"] for r in rows)/result["on_tp"]
    result["mean_piece_f1"] = mean(r["on_f1"] for r in rows)
    result["within_5pp"] = sum(r["delta_stock_pp"] >= -5 for r in rows)
    result["capped_bins"] = sum(r["capped_bins"] for r in rows)
    result["duplicate_attacks"] = sum(r["duplicate_attacks"] for r in rows)
    return result


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k:round(v, 6) if isinstance(v, float) else v for k,v in row.items()})


def main():
    controls = json.loads((OUT/"controls.json").read_text())
    output = Path("benchmarks/results3")
    output.mkdir(exist_ok=True)
    rows, sources = [], []
    for group, ids in GROUPS.items():
        for i in ids:
            info = controls[str(i)]
            runs = json.loads((OUT/f"{i}-runs.json").read_text())["runs"]
            assert set(map(int, runs)) == {*range(START+50, END+2001, 50), 30000}
            metadata = json.loads((OUT/f"{i}.json").read_text())
            assert metadata["split"] == "validation"
            mid = OUT/f"{i}.mid"
            ref = midi_events(mid)
            sources.append(dict(id=i, group=group, **metadata, attacks=len(ref["on"]),
                                releases=len(ref["key"]), sustained_ends=len(ref["off"]),
                                transitions=len(ref["pedal"]),
                                midi_sha256=hashlib.sha256(mid.read_bytes()).hexdigest(),
                                wav_sha256=info["wav_hash"], prompt_tokens=len(info["prompt"]),
                                capped_prefixes=sum(x["stop"]=="limit" for x in runs.values())))
            baseline = metrics(ref, info["stock"], int(info["stock"]["stop"]=="limit"))
            full = metrics(ref, runs["30000"], int(runs["30000"]["stop"]=="limit"))
            conditions = [("stock", 0, 0, baseline), ("full", 0, 0, full)]
            for width, shift in ((50, 0), (250, 0), (250, 100)):
                for delay in DELAYS:
                    conditions.append((delay, width, shift,
                                       metrics(ref, *stitch(runs, width, shift, delay))))
            for delay, width, shift, values in conditions:
                rows.append(dict(id=i, group=group, delay=delay, width=width, shift=shift,
                                 delta_stock_pp=100*(values["on_f1"]-baseline["on_f1"]),
                                 delta_full_pp=100*(values["on_f1"]-full["on_f1"]), **values))

    summary = []
    for group in ("all", *GROUPS):
        for delay, width, shift, _ in conditions:
            subset = [r for r in rows if (group=="all" or r["group"]==group) and
                      (r["delay"], r["width"], r["shift"]) == (delay, width, shift)]
            summary.append(dict(group=group, delay=delay, width=width, shift=shift, **aggregate(subset)))
    write_csv(output/"scores.csv", rows)
    write_csv(output/"summary.csv", summary)
    write_csv(output/"sources.csv", sources)


if __name__ == "__main__":
    main()
