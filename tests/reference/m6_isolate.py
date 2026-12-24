"""Export identical first-block Q/K/V and compare encoder rounding in isolation."""
import argparse
import csv
from pathlib import Path
from unittest.mock import patch

from safetensors.torch import load_file, save_file
import torch
from torch.nn import functional as F

from decoder_validation import IDS, Runner, check_sources
from m6_audio import tables, TABLES

ROOT = Path("build/m6/review")
PCM = Path("build/m6")
TRACES = Path("build/m56/all")


@torch.inference_mode()
def export():
    torch.manual_seed(42)
    torch.backends.cuda.enable_cudnn_sdp(False)
    runner = Runner()
    assert tables(runner.audio) == TABLES.read_bytes().replace(b"\r\n", b"\n")
    sdpa = F.scaled_dot_product_attention
    ROOT.mkdir(exist_ok=True)
    for i in IDS:
        pcm = load_file(PCM / f"{i}.safetensors")["pcm"]
        saved = {}

        def capture(*args, **kwargs):
            y = sdpa(*args, **kwargs)
            if "attention" not in saved:
                for key in ("query", "key", "value", "attention"):
                    x = y if key == "attention" else kwargs[key]
                    assert x.dtype == torch.bfloat16 and x.shape == (1, 12, 1500, 64)
                    saved[key] = x.transpose(1, 2).reshape(1500, 768).contiguous().cpu()
            return y

        def position(module, inputs):
            saved["position"] = inputs[0][0].float().contiguous().cpu()

        hook = runner.model.encoder.blocks[0].register_forward_pre_hook(position)
        try:
            with torch.autocast("cuda", dtype=torch.bfloat16), patch.object(F, "scaled_dot_product_attention", capture):
                mel = runner.audio.log_mel(pcm[None].cuda())
                result = runner.model.encoder(xa=mel)[0].float().cpu()
        finally:
            hook.remove()
        for mode in ("int8", "bf16"):
            assert torch.equal(result, load_file(TRACES / f"{mode}-{i}.safetensors")["encoder"])
        saved["mel"] = mel[0].T.float().contiguous().cpu()
        saved["encoder"] = result.contiguous()
        save_file(saved, ROOT / f"{i}.safetensors")


VARIANTS = ("native", "reverse", "welford", "both")


@torch.inference_mode()
def propagate():
    """Change the position input alone, then use all six original Aria blocks."""
    torch.manual_seed(42)
    torch.backends.cuda.enable_cudnn_sdp(False)
    encoder = Runner().model.encoder

    def finish(x):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            x = x[None].cuda().bfloat16()
            states = [x.float()]
            for block in encoder.blocks:
                x = block(x)
                states.append(x.float())
            states.append(encoder.ln_post(x))
        return torch.stack(states).cpu()

    with (ROOT / "propagation.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["id", "stage", "changed", "count", "max_abs", "rmse"])
        for i in IDS:
            ref = load_file(ROOT / f"{i}.safetensors")
            position = torch.from_file(str(ROOT / f"{i}-position.f32"), size=1500 * 768).reshape(1500, 768)
            control = finish(ref["position"])
            assert torch.equal(control[-1, 0], ref["encoder"])
            trial = finish(position)
            delta = trial - control
            for name, d in zip(["position", *[f"block{j}" for j in range(6)], "encoder"], delta, strict=True):
                writer.writerow([i, name, d.count_nonzero().item(), d.numel(),
                                 d.abs().max().item(), d.square().mean().sqrt().item()])
            dest = ROOT / "position"
            dest.mkdir(exist_ok=True)
            prompt = load_file(TRACES / f"int8-{i}.safetensors")["prompt"]
            assert torch.equal(prompt, load_file(TRACES / f"bf16-{i}.safetensors")["prompt"])
            save_file({"encoder": trial[-1, 0].contiguous(), "prompt": prompt}, dest / f"{i}.safetensors")


def package():
    for i in IDS:
        for mode in ("int8", "bf16"):
            trace = load_file(TRACES / f"{mode}-{i}.safetensors")
            for variant in VARIANTS:
                dest = ROOT / variant / mode
                dest.mkdir(exist_ok=True, parents=True)
                data = ROOT / f"{i}-{variant}.f32"
                assert data.stat().st_size == 1500 * 768 * 4
                x = torch.from_file(str(data), size=1500 * 768, dtype=torch.float32).reshape(1500, 768)
                assert torch.isfinite(x).all()
                # Keep the original logits, choices and prompt for matched histories.
                save_file({**trace, "encoder": x}, dest / f"{i}.safetensors")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["export", "package", "propagate"])
    args = parser.parse_args()
    if not __debug__ or torch.__version__ != "2.5.0+cu124":
        parser.error("use the pinned M4 environment with assertions enabled")
    torch.set_num_threads(3)
    check_sources()
    {"export": export, "package": package, "propagate": propagate}[args.action]()
