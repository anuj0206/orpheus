"""Ask eager Aria to predict specific native choices given identical native history."""
import json
from pathlib import Path

import torch
from safetensors.torch import load_file
from decoder import tr, variant

OUT = Path("build/m5")
PROBES = {"int8-1274": [698, 699, 700], "bf16-534": [198]}


@torch.inference_mode()
def replay(model, record):
    case = record["case"]
    trace = load_file(f"build/m4-probes/{case}.safetensors", device="cuda")
    audio = trace["encoder"][None]
    assert trace["prompt"].tolist() == [0.0]
    tokens = torch.tensor([[0, *record["native"]]], device="cuda")
    pos = torch.arange(4096, device="cuda")
    first = record["first_difference"]["step"]
    targets = [first, *PROBES[case]]
    rows = []
    with torch.autocast("cuda", dtype=torch.bfloat16):
        tr.prefill(model, tokens[:, :1], audio, pos[:1], pos[:1500])
        with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
            for step in range(1, max(targets) + 1):
                scores, _ = tr.decode_token(model, tokens[:, step:step+1], audio,
                                            pos[step:step+1], pos[:0])
                if step not in targets:
                    continue
                if step == first:
                    # On the shared history reproduce the original reference exactly.
                    assert torch.equal(scores[0], trace["logits"][step])
                scores[:, 389] *= 1.05
                choice = tr.recalculate_tok_ids(scores, scores.argmax(-1)).item()
                top = scores[0].float().sort(descending=True, stable=True)
                token, best, runner_up, margin = record["free_ranks"][step]
                assert record["native"][step] == token
                rows.append(dict(case=case, step=step, native=token, native_top=best, native_second=runner_up,
                                 native_margin=margin, eager=choice, eager_top=top.indices[0].item(),
                                 eager_second=top.indices[1].item(), eager_margin=(top.values[0]-top.values[1]).item()))
    return rows


if __name__ == "__main__":
    torch.manual_seed(42)
    torch.backends.cuda.enable_cudnn_sdp(False)
    results = []
    for mode in ("int8", "bf16"):
        runner, _ = variant(mode)
        for record in map(json.loads, (OUT / f"{mode}.jsonl").read_text(encoding="utf-8-sig").splitlines()):
            if record["case"] in PROBES:
                results.extend(replay(runner.model, record))
        del runner
    assert {row["case"] for row in results} == set(PROBES)
    (OUT / "reverse.jsonl").write_text("".join(json.dumps(row) + "\n" for row in results))
