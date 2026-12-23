"""Check whether BF16 weight storage translates to faster free-running inference."""
import json
from pathlib import Path
from statistics import median
from unittest.mock import patch

import torch

from compare1 import compare_events, read
from file1 import Runner, inputs, tr

OUT = Path("build/experiment5")


@torch.inference_mode()
def main():
    OUT.mkdir(exist_ok=True, parents=True)
    torch.backends.cuda.enable_cudnn_sdp(False)
    tr.tqdm = lambda it, **kwargs: it
    clips = inputs()
    variants = {"stock": Runner(), "bf16": Runner()}
    count = 0
    for block in variants["bf16"].model.decoder.blocks:
        for layer in (block.attn.combined_qkv, block.mlp[0], block.mlp[2]):
            count += layer.weight.numel()
            layer.bfloat16()
    tr.decode_token = torch.compile(tr.decode_token, mode="reduce-overhead", fullgraph=True)
    report = dict(parameters=count, torch=torch.__version__, gpu=torch.cuda.get_device_name(), clips={})
    baseline = read(Path("benchmarks/compiled1.json"))
    for name in ("short","long"):
        output = {}
        results = report["clips"][name] = {}
        for mode, runner in variants.items():
            def save(*args, **kwargs):
                output[mode] = original(*args, **kwargs)
                return output[mode]
            original = tr.transcribe_file
            with patch.object(tr, "transcribe_file", save):
                warm = runner.run(name,clips[name],OUT)
            if mode=="stock":
                assert warm["sha256"] == baseline["clips"][name]["first"]["sha256"]
            results[mode] = dict(notes=warm["notes"],tokens=warm["tokens"],sha256=warm["sha256"],seconds=[])
            print(name, mode, "warmed", warm["notes"], flush=True)
        results["events"] = {kind:compare_events(output["stock"],output["bf16"],kind)
                             for kind in ("on","off","pedal")}
        for i in range(4):
            for mode in (list(variants) if i%2==0 else list(reversed(variants))):
                row = variants[mode].run(name, clips[name], OUT)
                assert row["sha256"] == results[mode]["sha256"]
                results[mode]["seconds"].append(row["seconds"])
                print(name,mode,row["seconds"],flush=True)
        for mode in variants:
            results[mode]["median_s"] = median(results[mode]["seconds"])
        (OUT/"storage.json").write_text(json.dumps(report,indent=2)+"\n")


if __name__=="__main__":
    main()
