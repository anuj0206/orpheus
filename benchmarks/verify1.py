"""CPU checks for a local Experiment 1 run, including captured tensors."""
import json
import sys
from pathlib import Path
from statistics import median

import torch
from safetensors.torch import load_file

from file1 import digest, inputs


def verify(root):
    report = json.loads((root / "summary.json").read_text())
    for name, pcm in inputs().items():
        clip = report["clips"][name]
        final = json.loads((root / f"{name}-reconciled.json").read_text())
        for run in [clip["profile"], *clip["warm"]] + ([clip["first"]] if "first" in clip else []):
            assert digest(final) == run["sha256"], (name, "output mismatch")
            assert len(final) == run["tokens"]
            assert sum(t[0] == "on" for t in final) == run["notes"]
        if name != "silence":
            warm = median(row["seconds"] for row in clip["warm"])
            assert abs(len(pcm) / 16000 / warm - clip["median_speed_x"]) < 1e-6
        windows = clip["profile"]["windows"]
        assert len(windows) == (4 if name == "long" else 1)
        for i, row in enumerate(windows):
            meta = json.loads((root / f"{name}-{i}.json").read_text())
            tensors = load_file(root / f"{name}-{i}.safetensors")
            for key, shape in dict(pcm=(480000,), mel=(1, 512, 3000),
                                   encoder=(1, 1500, 768), first_logits=(1, 3419)).items():
                assert tensors[key].shape == shape and torch.isfinite(tensors[key]).all(), key
            part = pcm[i*160000:i*160000+480000]
            assert torch.equal(tensors["pcm"][:len(part)], part)
            assert not tensors["pcm"][len(part):].any()
            assert len(meta["prompt"]) == row["prompt"]
            assert len(meta["selected_ids"]) == row["steps"]
            assert all(0 <= x < 3419 for x in meta["selected_ids"])
            if row["stop"] == "limit":
                assert row["steps"] + row["prompt"] == 4095
                print(name, i, "WARNING context limit")
            else:
                assert row["stop"] in ("boundary", "eos")
        print(name, "verified", len(windows), "windows")


if __name__ == "__main__":
    verify(Path(sys.argv[1] if len(sys.argv) > 1 else "build/file1"))
