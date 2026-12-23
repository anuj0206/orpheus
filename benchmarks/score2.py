"""Score stitched bins against aligned validation performance MIDI."""
import hashlib
import json
from functools import lru_cache
from pathlib import Path

import mido

from fetch2 import IDS, OUT, START, END, BIN, DELAYS


def truth(path, start, end):
    elapsed = 0
    events = []
    for msg in mido.MidiFile(path):
        elapsed += msg.time * 1000
        if elapsed >= end:
            break
        if elapsed >= start and msg.type == "note_on" and msg.velocity:
            events.append((round(elapsed, 4), msg.note, msg.velocity))
    return events


def match(ref, pred):
    pairs = []
    for pitch in {r[1] for r in ref}:
        a = sorted(r for r in ref if r[1] == pitch)
        b = sorted(r for r in pred if r[1] == pitch)

        @lru_cache(None)
        def solve(i, j):
            if not i or not j:
                return 0, 0, []
            choices = [solve(i-1, j), solve(i, j-1)]
            dt = abs(a[i-1][0] - b[j-1][0])
            if dt <= 50:
                n, err, prev = solve(i-1, j-1)
                choices.append((n+1, err+dt, prev+[(a[i-1], b[j-1])]))
            return max(choices, key=lambda x: (x[0], -x[1]))

        pairs.extend(solve(len(a), len(b))[2])
    return pairs


def score(ref, pred):
    pairs = match(ref, pred)
    n = len(pairs)
    return dict(tp=n, fp=len(pred)-n, fn=len(ref)-n,
                precision=n/len(pred) if pred else None, recall=n/len(ref) if ref else None,
                f1=2*n/(len(ref)+len(pred)) if ref or pred else None,
                onset_mae_ms=sum(abs(a[0]-b[0]) for a,b in pairs)/n if n else None,
                velocity_mae=sum(abs(a[2]-b[2]) for a,b in pairs)/n if n else None)


def stitch(runs, start, end, width, delay):
    result, failures = [], []
    for t in range(start + width, end + 1, width):
        row = runs[str(t+delay)]
        if row["stop"] == "limit":
            failures.append(t)
        result.extend(n for n in row["notes"] if t-width <= n[0] < t)
    return result, failures


def main():
    report = dict(start=START, end=END, bin_ms=BIN, pieces={})
    for i in IDS:
        data = json.loads((OUT/f"{i}-runs.json").read_text())
        path = OUT/f"{i}.mid"
        ref = truth(path, START, END)
        runs = data.pop("runs")
        scores = dict(stock=score(ref, data.pop("stock")), full=score(ref, runs["30000"]["notes"]))
        assert runs["30000"]["stop"] != "limit"
        for delay in DELAYS:
            pred, failures = stitch(runs, START, END, BIN, delay)
            scores[delay] = dict(**score(ref, pred), capped_bins=failures)
        report["pieces"][i] = dict(**data, source=json.loads((OUT/f"{i}.json").read_text()),
                                   midi_hash=hashlib.sha256(path.read_bytes()).hexdigest(),
                                   labels=len(ref), scores=scores)
        print(i, len(ref), [(k, round(v["f1"], 3), v.get("capped_bins")) for k,v in scores.items()])
    Path("benchmarks/pilot2.json").write_text(json.dumps(report, indent=2)+"\n")


if __name__ == "__main__":
    main()
