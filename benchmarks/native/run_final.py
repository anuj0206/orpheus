"""Run the three M5.6 paths, one fresh process per cold sample."""
import argparse
from itertools import permutations
import json
from pathlib import Path
import subprocess
from time import perf_counter

MODES = ("eager", "graphs", "default")


def cold(argv, path, round_id):
    begin = perf_counter()
    with subprocess.Popen([*argv, str(path)], stdout=subprocess.PIPE, text=True) as child:
        marker = child.stdout.readline()
        launch_ms = (perf_counter() - begin) * 1000
        rest = child.stdout.read()
        if child.wait() or marker.strip() != "ready":
            raise RuntimeError(f"invalid startup response: {marker} {rest}")
    result = json.loads(rest)
    assert result["mode"] == MODES[path] and result["graphs"] == (6 if path else 0)
    return dict(round=round_id, ready_ms=launch_ms, **result)


def run(exe, out, mode):
    model, inputs = f"build/piano-{mode}.safetensors", "build/m4"
    with (out / f"{mode}-warm.jsonl").open("w") as file:
        subprocess.run([exe, "--final", model, inputs], stdout=file, check=True)
    expected = None
    with (out / f"{mode}-cold.jsonl").open("w") as file:
        for i, order in enumerate(permutations(range(3))):
            for path in order:
                row = cold([exe, "--cold", model, inputs], path, i)
                outputs = row.pop("outputs")
                if expected is None:
                    expected = outputs
                assert outputs == expected and [r[1] for r in outputs] == [85, 499, 85]
                print(json.dumps(row, separators=(",", ":")), file=file, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("exe", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    if not __debug__:
        raise SystemExit("Enable assertions to compare the cold outputs.")
    args.out.mkdir(parents=True, exist_ok=True)
    for mode in ("int8", "bf16"):
        run(args.exe, args.out, mode)
