"""Verify native MIDI round trips and score 30 s files. Publish only aggregates."""
from collections import Counter
import json
from pathlib import Path
from statistics import median
import sys

import mido

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch3 import IDS, OUT
import score3
from score2 import match
from verify3 import assignment

ROOT = Path("build/m7/files")
MODES = ("timeline", "tokens", "reference", "centered", "linear", "shuffle")
SLICES = {"full": (0, 30000), "opening": (0, 10000), "middle": (10000, 20000),
          "tail": (20000, 30000), "seam1": (9750, 10250), "seam2": (19750, 20250)}


def row(i, mode):
    return json.loads((ROOT / f"{i}-{mode}.json").read_text())


def verify_midi(path, events, samples):
    midi = mido.MidiFile(path)
    assert midi.type == 0 and midi.ticks_per_beat == 500 and len(midi.tracks) == 1
    actual, expected, active = [], [], {}
    t = 0
    for msg in midi.tracks[0]:
        t += msg.time
        if msg.is_meta:
            if msg.type == "set_tempo":
                assert msg.tempo == 500000
            continue
        assert msg.type in ("note_on", "note_off") and msg.channel == 0
        if msg.type == "note_on":
            assert msg.note not in active and msg.velocity > 0
            active[msg.note] = t, msg.velocity
        else:
            start, velocity = active.pop(msg.note)
            actual.append((msg.note, velocity, start, t))
    assert not active and t == (samples+8)//16
    for kind, sample, pitch, velocity, note_id, _ in events:
        if kind == 0:
            assert note_id not in active
            active[note_id] = pitch, max(1, velocity), (sample+8)//16
        elif kind == 1:
            p, v, start = active.pop(note_id)
            assert pitch == p
            expected.append((pitch, v, start, max(start+1, (sample+8)//16)))
    assert not active and sorted(actual) == sorted(expected)


def prediction(events):
    result = {k: [] for k in score3.KINDS}
    for kind, sample, pitch, velocity, _, _ in events:
        k = ("on", "off", "pedal", "pedal")[kind]
        result[k].append((sample/16, pitch if kind < 2 else kind-2, velocity))
    return result


def evaluate(selected, labels, span):
    tp, total = Counter(), Counter()
    error = duplicates = 0
    for key, output in selected.items():
        for kind in score3.KINDS:
            ref, hyp = [[e for e in events[kind] if span[0] <= e[0] < span[1]]
                        for events in (labels[key], output)]
            pairs = match(ref, hyp)
            assert len(pairs) == assignment(ref, hyp)[0]
            total[kind] += len(ref)+len(hyp)
            tp[kind] += len(pairs)
            if kind == "on":
                duplicates += len(hyp) - len({(t,p) for t,p,_ in hyp})
                error += sum(abs(a[2]-b[2]) for a,b in pairs)
    return dict(f1={k: round(2*tp[k]/total[k], 6) if total[k] else None for k in score3.KINDS},
                velocity_mae=round(error/tp["on"], 4) if tp["on"] else None, duplicates=duplicates)


def main():
    if not __debug__:
        raise RuntimeError("enable assertions")
    score3.START, score3.END = SLICES["full"]
    labels = {i: score3.midi_events(OUT / f"{i}.mid") for i in IDS}
    for mode in MODES:
        selected = {}
        rows = [row(i, mode) for i in IDS]
        differences = Counter()
        for i, data in zip(IDS, rows):
            assert data["samples"] == 480000 and not data["retries"]
            assert data["calls"] == (3 if mode == "centered" else 2)
            verify_midi(ROOT / f"{i}-{mode}.mid", data["events"], data["samples"])
            selected[i] = prediction(data["events"])
            before = row(i, "timeline")
            if mode in {"reference", "tokens", "shuffle"}:
                assert before["raw"][0] == data["raw"][0]
                a, b = before["prompts"][1], data["prompts"][1]
                differences["prompt"] += a != b
                differences["held_set"] += set(a[:a.index(0)]) != set(b[:b.index(0)])
                differences["continuation"] += before["raw"][1] != data["raw"][1]
            differences["events"] += before["events"] != data["events"]
        total = sum(r["ms"] for r in rows)
        print(json.dumps(dict(mode=mode, files=len(rows), calls=sum(r["calls"] for r in rows),
                              model_load_ms=round(rows[0]["load_ms"], 2),
                              median_file_ms=round(median(r["ms"] for r in rows), 2),
                              total_ms=round(total, 2), throughput=round(360000/total, 2),
                              median_prompt_ms=round(median(r["prompt_ms"] for r in rows), 5),
                              different_files_vs_timeline=differences,
                              scores={k: evaluate(selected, labels, span) for k, span in SLICES.items()}),
                         separators=(",", ":")), flush=True)


if __name__ == "__main__":
    main()
