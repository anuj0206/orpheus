"""Replay orpheus-selection's saved BF16 rows under the pinned Aria policy."""
import argparse
import json
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "benchmarks"))
from file1 import tr


@torch.inference_mode()
def replay(path):
    rows = torch.frombuffer(bytearray(path.read_bytes()), dtype=torch.bfloat16).view(-1, 3419).cuda()
    ids = torch.frombuffer(bytearray(path.with_suffix(".i32").read_bytes()), dtype=torch.int32)
    assert rows.size(0) == ids.numel()
    # Preserve both batch-one reductions and the original in-place BF16 pedal bias.
    with torch.autocast("cuda", dtype=torch.bfloat16):
        rows[:, 389] *= 1.05
        choices = torch.cat([tr.recalculate_tok_ids(row, row.argmax(-1)) for row in rows.split(1)]).cpu()
    diff = (choices != ids).nonzero().flatten()
    examples = [{"step": int(i), "native": int(ids[i]), "aria": int(choices[i])} for i in diff[:4]]
    result = dict(case=path.stem, rows=len(ids), different=len(diff), examples=examples)
    if path.stem == "int8-87":
        result["step518"] = dict(native=int(ids[518]), aria=int(choices[518]))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    files = sorted(args.directory.glob("*.bf16"))
    if not files:
        parser.error("no BF16 traces found")
    # Match the warmed TorchScript graph used for steady-state generation.
    # The first invocation can round an exactly half-integral ID differently.
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        scores = torch.full((1, 3419), -100., dtype=torch.bfloat16, device="cuda")
        scores[:, 404:406] = 0
        for _ in range(3):
            choice = tr.recalculate_tok_ids(scores, scores.argmax(-1))
        assert choice.item() == 405, "review pinned Aria rounding before comparing rows"
    for path in files:
        print(json.dumps(replay(path)), flush=True)
