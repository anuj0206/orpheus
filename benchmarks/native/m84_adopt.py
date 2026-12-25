"""Audit the production dispatch against its paired M8.3 control."""
import argparse
import json
from pathlib import Path

from m83_score import check_metadata, dist, updates, verify


def report(mode):
    header, *rows = map(json.loads, Path(f"build/m84/adopt-{mode}.jsonl").read_text().splitlines())
    meta = check_metadata(header, mode)
    assert len(rows) == 1440
    base, tuned = (updates([r for r in rows if r["kernel"] == k]) for k in "RG")
    verify(tuned.values(), base)
    saved = [base[k]["wall"] - r["wall"] for k, r in tuned.items()]
    for name, group in (("native", base), ("tuned", tuned)):
        times = sorted(r["wall"] for r in group.values())
        yield dict(**meta, trial=name, samples=len(times), wall_ms=dist(times),
                   p99_ms=times[(99*len(times)-1)//100], within_50=sum(t <= 50 for t in times),
                   paired_saved_ms=dist(saved) if group is tuned else None,
                   faster=sum(t > 0 for t in saved) if group is tuned else None,
                   steps=sum(r["steps"] for r in group.values()), changed_tokens=0)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("revision","driver","power"):
        parser.add_argument("--"+arg, required=True)
    args = vars(parser.parse_args())
    for mode in ("int8","bf16"):
        for row in report(mode):
            print(json.dumps(dict(args, **row), separators=(",",":"), allow_nan=False))
