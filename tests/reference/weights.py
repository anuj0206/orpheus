"""Compare native files with all original tensors and the CUDA Experiment 6 packer."""
import argparse
from pathlib import Path
import sys

import torch
from safetensors import safe_open

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "benchmarks"))
from gemv5 import pack


def compare(path, expected, mode):
    checked = 0
    with safe_open(path, framework="pt", device="cpu") as artifact:
        if artifact.metadata()["precision"] != mode or set(artifact.keys()) != set(expected):
            raise ValueError(f"{path}: incorrect precision or tensor names")
        for name, ref in expected.items():
            actual = artifact.get_tensor(name)
            if ref.dtype != actual.dtype or ref.shape != actual.shape:
                raise ValueError(f"{name}: incorrect shape or dtype")
            # Compare bits, including signs of zero.
            mismatches = int((ref.view(torch.uint8) != actual.view(torch.uint8)).sum())
            if mismatches:
                raise ValueError(f"{mode} {name}: {mismatches} mismatched bytes")
            checked += ref.nbytes
    print(f"{mode}: {len(expected)} tensors, {checked} bytes identical")


def main():
    parser = argparse.ArgumentParser()
    for key in ("checkpoint", "int8", "bf16"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    with safe_open(args.checkpoint, framework="pt", device="cpu") as source:
        original = {key.removeprefix("_orig_mod."): source.get_tensor(key) for key in source.keys()}
        if len(original) != 168:
            raise ValueError("unexpected source checkpoint")
        int8, bf16 = dict(original), dict(original)
        for block in range(6):
            prefix = f"decoder.blocks.{block}."
            keys = [prefix + f"attn.{p}.weight" for p in ("query", "key", "value")]
            qkv = torch.cat([original[key] for key in keys])
            for key in keys:
                del int8[key], bf16[key]
            for suffix in ("attn.combined_qkv", "mlp.0", "mlp.2"):
                name = prefix + suffix + ".weight"
                matrix = (qkv if suffix == "attn.combined_qkv" else original[name]).cuda()
                q, _, scales, _ = pack(matrix, None, 8)
                int8[name] = q.view_as(matrix).cpu()
                int8[prefix + suffix + ".scales"] = scales.view(matrix.size(0), -1).cpu()
                bf16[name] = matrix.bfloat16().cpu()
        compare(args.int8, int8, "int8")
        compare(args.bf16, bf16, "bf16")


if __name__ == "__main__":
    main()
