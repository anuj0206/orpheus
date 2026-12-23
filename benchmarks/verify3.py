"""Recheck each scored condition using a separate event selector and assignment solver."""
import csv
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from fetch3 import OUT, IDS, START, END, DELAYS
from score2 import truth
from score3 import midi_events


def assignment(ref, pred):
    if not ref or not pred:
        return 0, 0
    a, b = np.array(ref), np.array(pred)
    dt = np.abs(a[:, None, 0] - b[:, 0])
    ok = (a[:, None, 1] == b[:, 1]) & (dt <= 50)
    # One invalid edge costs more than all valid timing errors combined.
    i, j = linear_sum_assignment(np.where(ok, dt, (len(ref)+1)*51))
    keep = ok[i, j]
    return int(keep.sum()), dt[i, j][keep].sum()


def main():
    controls = json.loads((OUT/"controls.json").read_text())
    with Path("benchmarks/results3/scores.csv").open() as f:
        rows = list(csv.DictReader(f))
    checks = 0
    for piece in IDS:
        midi = OUT/f"{piece}.mid"
        ref = midi_events(midi)
        assert ref["on"] == truth(midi, START, END)
        runs = json.loads((OUT/f"{piece}-runs.json").read_text())["runs"]
        subset = [r for r in rows if int(r["id"]) == piece]
        assert len(subset) == 2 + 3*len(DELAYS)
        for r in subset:
            width, shift = int(r["width"]), int(r["shift"])
            for kind, labels in ref.items():
                key = "off" if kind == "key" else kind
                if width:
                    delay = int(r["delay"])
                    pred = []
                    for cutoff, run in runs.items():
                        for event in run[key]:
                            right = event[0] + width - (event[0]-START-shift) % width
                            if min(right, END) + delay == int(cutoff):
                                pred.append(event)
                else:
                    source = runs["30000"] if r["delay"]=="full" else controls[str(piece)]["stock"]
                    pred = source[key]
                count, error = assignment(labels, pred)
                assert count == int(r[kind+"_tp"])
                assert len(pred)-count == int(r[kind+"_fp"])
                assert len(labels)-count == int(r[kind+"_fn"])
                if count:
                    assert abs(error/count-float(r[kind+"_mae_ms"])) < 1e-6
                checks += 1
    print(checks, "event comparisons verified")


if __name__ == "__main__":
    main()
