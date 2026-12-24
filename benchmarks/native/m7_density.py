"""Measure aggregate note density in the local MAESTRO v3 validation split."""
import csv
import io
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from zipfile import ZipFile

import mido
import numpy as np

ARCHIVE = Path("build/maestro-midi.zip")
BASE = "maestro-v3.0.0/"
SEC = 1_000_000


def measure(data):
    t = 0.0
    on, off, pedal = [], [], []
    held, released = set(), set()
    down = False
    for msg in mido.MidiFile(file=io.BytesIO(data)):
        t += msg.time
        now = round(t * SEC)
        if msg.type == "note_on" and msg.velocity:
            if msg.note in held:
                off.append(now)
            held.add(msg.note)
            released.discard(msg.note)
            on.append(now)
        elif msg.type in ("note_off", "note_on") and msg.note in held:
            if down:
                released.add(msg.note)
            else:
                held.remove(msg.note)
                off.append(now)
        elif msg.type == "control_change" and msg.control == 64 and down != (msg.value >= 64):
            down = not down
            pedal.append(now)
            if not down:
                off.extend([now] * len(released))
                held.difference_update(released)
                released.clear()
    assert len(on) - len(off) == len(held)
    on, off, pedal = [np.array(a, dtype=np.int64) for a in (on, off, pedal)]
    duration = round(t * SEC)
    starts = np.arange(0, duration - 20 * SEC + 1, 10 * SEC)

    def count(a, s, d):
        return a.searchsorted(s + d) - a.searchsorted(s)

    def cost(duration):
        return (3 * count(on, starts, duration) + 2 * count(off, starts, duration)
                + 2 * count(pedal, starts, duration))

    prev = on.searchsorted(starts) - off.searchsorted(starts) + pedal.searchsorted(starts) % 2
    # One BOS and one stop choice. Approximate load, not generated decoder length.
    load = cost(20 * SEC) + prev + 2
    # Model a 10 s history followed by 10 s of new audio. The forecast
    # only sees the first half, even for the first interval of each piece.
    forecast = 2 * cost(10 * SEC) + prev + 2
    rolling = [int(count(on, on, d).max()) for d in (100_000, SEC, 10*SEC, 20*SEC)]
    return duration, len(on), rolling, count(on, starts, 20 * SEC), load, forecast


if __name__ == "__main__":
    with ZipFile(ARCHIVE) as z:
        rows = csv.DictReader(io.StringIO(z.read(BASE + "maestro-v3.0.0.csv").decode()))
        files = [z.read(BASE + r["midi_filename"]) for r in rows if r["split"] == "validation"]
    with ProcessPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(measure, files))
    durations, attacks, rolling, counts, costs, predictions = zip(*results)
    load, forecast = np.concatenate(costs), np.concatenate(predictions)
    print("Recordings, hours, attacks:", len(results), sum(durations) / 3.6e9, sum(attacks))
    print("Peak attacks in rolling 100 ms, 1 s, 10 s and 20 s:", np.max(rolling, axis=0))
    print("Full 20 s intervals at a 10 s stride:", len(load))
    for label, values in (("Attacks", np.concatenate(counts)), ("Estimated tokens", load)):
        print(label, "p50/p95/p99/max:", np.percentile(values, [50, 95, 99, 100]))
    print("Estimated overflows:", int((load > 4095).sum()))
    for threshold in (3072, 3276, 3686):
        flagged = forecast >= threshold
        heavy = load >= threshold
        print("Threshold, flagged, actual above threshold, both, peak unflagged:",
              threshold, int(flagged.sum()), int(heavy.sum()), int((heavy & flagged).sum()),
              int(load[~flagged].max()))
