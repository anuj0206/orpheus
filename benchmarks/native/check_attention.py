"""Compare all native M5.3 output changes without archiving token sequences."""
from collections import Counter
import csv
import json
from pathlib import Path
from itertools import zip_longest
import argparse


def load(path):
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines()]
    by_name = {r["window"]: r for r in rows}
    assert len(by_name) == len(rows)
    return by_name


def events(row):
    ids = row["tokens"][:row["complete"]]
    seen = Counter()
    result = {}
    i = 0
    while i < len(ids):
        op, time = ids[i:i + 2]
        assert 133 <= op <= 390 and 418 <= time < 2418
        vel = 5 * (ids[i + 2] - 392) if op <= 260 else 0
        assert 0 <= vel <= 125
        seen[op] += 1
        result[op, seen[op]] = ((time - 418) * 10, vel, len(result))
        i += 3 if op <= 260 else 2
    return result


def diff(before, after):
    assert before["window"] == after["window"] and before["precision"] == after["precision"]
    changes = [i for i, (a, b) in enumerate(zip_longest(before["tokens"], after["tokens"])) if a != b]
    left, right = events(before), events(after)
    shared = left.keys() & right.keys()
    times = [right[k][0] - left[k][0] for k in shared if left[k][0] != right[k][0]]
    return dict(first=changes[0] if changes else None, changed_slots=len(changes),
                stop_same=before["stop"] == after["stop"], steps_same=before["steps"] == after["steps"],
                complete_same=before["complete"] == after["complete"],
                missing=len(left.keys() - right.keys()), extra=len(right.keys() - left.keys()),
                reordered=sum(left[k][2] != right[k][2] for k in shared), retimed=len(times),
                max_shift_ms=max(map(abs, times), default=0),
                velocity=sum(left[k][1] != right[k][1] for k in shared))


def scores(path):
    with path.open(encoding="utf-8-sig") as f:
        return {(r["mode"], r["id"]): r for r in csv.DictReader(f) if r["source"] == "native"}


def compare(directory, baseline):
    old, new = scores(baseline / "scores.csv"), scores(directory / "scores.csv")
    cross = scores(directory / "cross-only" / "scores.csv")
    assert old.keys() == new.keys() == cross.keys() and len(old) == 24
    for mode in ("int8", "bf16"):
        audit = load(directory / f"{mode}-audit.jsonl")
        assert len(audit) == 15
        isolated = load(directory / "cross-only" / f"{mode}.jsonl")
        assert load(baseline / f"{mode}.jsonl") == load(directory / "ref" / f"{mode}.jsonl")
        for fixed in (True, False):
            ref = load(directory / f"{mode}-ref-fixed.jsonl" if fixed else baseline / f"{mode}.jsonl")
            test = load(directory / f"{mode}-candidate-fixed.jsonl" if fixed else directory / f"{mode}.jsonl")
            assert ref.keys() == test.keys() and len(ref) == (3 if fixed else 12)
            for key in sorted(ref):
                changes = diff(ref[key], test[key])
                record = audit[key]
                assert record["precision"] == mode and record["steps"] == ref[key]["steps"]
                if changes["first"] is not None:
                    assert changes["first"] == record["forks"][0]["step"]
                changes["same_history_changes"] = len(record["forks"])
                changes["cpu_gpu_differences"] = record["cpu_gpu_differences"]
                if not fixed:
                    changes["cross_only"] = diff(ref[key], isolated[key])
                    a, b = old[mode, key], new[mode, key]
                    for kind in ("on", "off", "pedal"):
                        for stat in ("tp", "fp", "fn"):
                            name = f"{kind}_{stat}"
                            changes[f"delta_{name}"] = int(b[name]) - int(a[name])
                            changes["cross_only"][f"delta_{name}"] = int(cross[mode, key][name]) - int(a[name])
                yield dict(precision=mode, window=key, **changes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--baseline", type=Path, default=Path("build/m4-validation"))
    args = parser.parse_args()
    for row in compare(args.directory, args.baseline):
        print(json.dumps(row, separators=(",", ":")))
