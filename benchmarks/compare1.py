"""Compare saved eager and compiled fixtures, and check the FP32 replay."""
from collections import Counter
import hashlib
import json
from pathlib import Path


def read(path):
    return json.loads(path.read_text())


def events(seq, kind):
    grouped = {}
    for i, t in enumerate(seq):
        if t[0] == kind:
            assert seq[i + 1][0] == "onset"
            if kind == "on":
                assert seq[i + 2][0] == "vel"
            grouped.setdefault(t[1], []).append(
                (seq[i + 1][1], seq[i + 2][1] if kind == "on" else 0))
    return grouped


def compare_events(a, b, kind):
    # Compare successive occurrences only where counts agree for that pitch.
    x, y = events(a, kind), events(b, kind)
    mismatch = {}
    dt, dv = [], []
    for pitch in sorted(set(x) | set(y)):
        left, right = x.get(pitch, []), y.get(pitch, [])
        if len(left) != len(right):
            mismatch[pitch] = [len(left), len(right)]
            continue
        for (t, v), (u, w) in zip(sorted(left), sorted(right)):
            dt.append(abs(t - u))
            dv.append(abs(v - w))
    return dict(count_mismatch=mismatch, pairs=len(dt), timing_ms=Counter(dt),
                velocity=Counter(dv))


def compare(a, b):
    result = {}
    for name, count in (("short", 1), ("long", 4), ("silence", 1)):
        rows = []
        for i in range(count):
            base = f"{name}-{i}"
            x, y = [read(d / (base + ".json")) for d in (a, b)]
            hashes = [hashlib.sha256((d / (base + ".safetensors")).read_bytes()).hexdigest()
                      for d in (a, b)]
            rows.append(dict(tensor_files=hashes, same_tensors=hashes[0] == hashes[1],
                             same_prompt=x["prompt"] == y["prompt"],
                             same_selected=x["selected_ids"] == y["selected_ids"],
                             same_raw=x["raw"] == y["raw"],
                             top_ids=[Counter(r["selected_ids"]).most_common(3) for r in (x, y)]))
        sequences = [read(d / (name + "-reconciled.json")) for d in (a, b)]
        result[name] = dict(same_output=sequences[0] == sequences[1], windows=rows)
        for kind in ("on", "off", "pedal"):
            result[name][kind] = compare_events(*sequences, kind)
    return result


if __name__ == "__main__":
    data = read(Path("benchmarks/decoder1.json"))["cases"]
    assert set(data) == {"1150", "1200", "1300", "2000"}
    for case in data.values():
        rows = case["traces"]
        assert not case["sweep_mismatches"]
        assert rows["forced_fp32"]["first_argmax_diff"] is None
        assert rows["forced_fp32"]["ids"] == rows["cached_fp32"]["ids"]
        assert all(row["stop"] != "timeout" for row in rows.values())
    result = compare(Path("build/eager"), Path("build/compiled"))
    print(json.dumps(result, indent=2))
