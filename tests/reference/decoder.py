"""Generate M4 traces with the pinned upstream decoder and Experiment 6 kernels."""
import argparse
from contextlib import nullcontext
import json
from pathlib import Path
import sys

import torch
from safetensors.torch import load_file, save_file

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "benchmarks"))
from packed6 import variant
from file1 import tr


@torch.inference_mode()
def capture(runner, name, limit, math_prefill, validation=False):
    if validation:
        window = load_file(f"build/m4-validation/{name}.safetensors", device="cuda")
        prompt = window["prompt"].int().tolist()
        audio = window["encoder"][None]
    else:
        base = Path("build/compiled") / name
        info = json.loads(base.with_suffix(".json").read_text())
        prompt = runner.tokenizer.encode([tuple(t) if isinstance(t, list) else t for t in info["prompt"]])
        audio = load_file(base.with_suffix(".safetensors"), device="cuda")["encoder"]
    model = runner.model
    ids = torch.tensor([prompt], device="cuda")
    positions = torch.arange(4096, device="cuda")
    logits, choices, layers = [], [], []
    handles = [layer.register_forward_hook(lambda m, args, out: layers.append(out[0].clone()))
               for layer in model.decoder.blocks]
    math = torch.nn.attention.SDPBackend.MATH
    with torch.autocast("cuda", dtype=torch.bfloat16):
        with torch.nn.attention.sdpa_kernel(math) if math_prefill else nullcontext():
            scores, _ = tr.prefill(model, ids, audio, positions[:len(prompt)], positions[:1500])
        for hook in handles:
            hook.remove()
        for step in range(min(limit, 4095 - len(prompt))):
            if step:
                pos = len(prompt) + step - 1
                with torch.nn.attention.sdpa_kernel(math):
                    scores, _ = tr.decode_token(model, choice[:, None], audio,
                                                positions[pos:pos+1], positions[:0])
            logits.append(scores[0].clone())
            scores[:, 389] *= 1.05
            choice = tr.recalculate_tok_ids(scores, scores.argmax(-1))
            token = choice.item()
            choices.append(token)
            if token == 1 or token >= 2418:
                break
    return {"prompt": torch.tensor(prompt, dtype=torch.float32),
            "encoder": audio[0].cpu(), "blocks": torch.stack(layers).cpu(),
            "logits": torch.stack(logits).cpu(), "ids": torch.tensor(choices, dtype=torch.float32)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("build/m4"))
    parser.add_argument("--math-prefill", action="store_true")
    parser.add_argument("--validation", action="store_true",
                        help="trace validation clips with matched-count regressions versus Experiment 6")
    parser.add_argument("--all-validation", action="store_true",
                        help="trace all labeled clips in both precisions for a paired comparison")
    args = parser.parse_args()
    if args.all_validation:
        from fetch3 import IDS
        args.validation = True
    args.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(42)
    torch.backends.cuda.enable_cudnn_sdp(False)
    for mode in ("int8", "bf16"):
        runner, _ = variant(mode)
        cases = [("short-0", 256), ("long-1", 1024), ("silence-0", 64)]
        if args.validation:
            selected = [1274, 534, 1159] if mode == "int8" else [534, 939]
            cases = [(str(i), 4096) for i in (IDS if args.all_validation else selected)]
        for name, limit in cases:
            trace = capture(runner, name, limit, args.math_prefill, args.validation)
            print(mode, name, len(trace["prompt"]), len(trace["ids"]),
                  trace["ids"][-5:].int().tolist(), flush=True)
            save_file(trace, args.out / f"{mode}-{name}.safetensors")
        del runner
