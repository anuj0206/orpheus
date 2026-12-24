"""Run M5.6 paired decoder probes on pre-encoded, local validation fixtures."""
import argparse
import json
from pathlib import Path
import subprocess

# The two exploratory variants were selected on the five M5.0 probes.
# They are explicit diagnostic choices and never selected by device dispatch.
VARIANTS = {
    "selector": {"int8": [], "bf16": []},
    "candidate": {"int8": ["--welford", "--tile-prefill", "--scaled-normalized"],
                  "bf16": ["--welford", "--scaled"]},
}


def run(exe, out, variant, precision, fixed):
    folder = out / variant
    folder.mkdir(parents=True, exist_ok=True)
    flags = ["--aria-selection", *VARIANTS[variant][precision]]
    model = f"build/piano-{precision}.safetensors"

    def invoke(action, inputs, path, allowed):
        with path.open("w") as file:
            rc = subprocess.run([exe, *flags, action, model, *inputs], stdout=file).returncode
        if rc not in allowed:
            raise RuntimeError(f"{variant}/{precision}/{action} failed with {rc}")
        return list(map(json.loads, path.read_text().splitlines()))

    if fixed:
        rows = invoke("--verify", ["build/m4"], folder / f"{precision}-fixed.jsonl", (0,))
        assert len(rows) == 3
        return
    inputs = sorted(Path("build/m4-validation").glob("*.safetensors"))
    probes = [out / "all" / f"{precision}-{p.name}" for p in inputs]
    assert len(inputs) == 12 and all(p.exists() for p in probes)
    free = invoke("--generate", inputs, folder / f"{precision}.jsonl", (0,))
    paired = invoke("--compare", probes, folder / f"{precision}-probes.jsonl", (0, 2))
    assert len(free) == len(paired) == 12
    for a, b in zip(free, paired):
        assert b["case"] == f"{precision}-{a['window']}"
        assert a["tokens"] == b["native"] and a["steps"] == b["steps"]
        assert a["stop"] == b["stop"] and a["complete"] == b["complete"]
    print(variant, precision, sum(b["forced_differences"] for b in paired), "forced differences", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("exe", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--variant", choices=VARIANTS)
    parser.add_argument("--precision", choices=("int8", "bf16"))
    parser.add_argument("--fixed", action="store_true")
    args = parser.parse_args()
    if not __debug__:
        parser.error("enable assertions to check graph and eager parity")
    for name in [args.variant] if args.variant else VARIANTS:
        for mode in [args.precision] if args.precision else ("int8", "bf16"):
            run(args.exe, args.out, name, mode, args.fixed)
