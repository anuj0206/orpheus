"""Capture real Q/K/V at the first divergent M4 steps, independently of native math."""
from pathlib import Path
from unittest.mock import patch

import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

from decoder import tr, variant


@torch.inference_mode()
def probe(runner, path, step, result):
    fixture = load_file(path, device="cuda")
    prompt = fixture["prompt"].long()[None]
    audio = fixture["encoder"][None]
    ids = fixture["ids"].long()
    pos = torch.arange(4096, device="cuda")
    # Replay against a fixed upstream prefix, including all prior cache writes.
    length = prompt.shape[1]
    sdpa = F.scaled_dot_product_attention
    calls = 0

    def capture(query, key, value, **kwargs):
        nonlocal calls
        output = sdpa(query=query, key=key, value=value, **kwargs)
        kind = "self" if calls % 2 == 0 else "cross"
        valid = length + step if kind == "self" else 1500
        if kind == "self":
            mask = kwargs["attn_mask"]
            assert mask[..., :valid].all() and not mask[..., valid:].any()
        else:
            assert key.shape[-2] == valid and kwargs.get("attn_mask") is None
        prefix = f"{path.stem}.{calls // 2}.{kind}."
        for name, t in (("q", query), ("k", key), ("v", value), ("out", output)):
            assert t.dtype == torch.bfloat16 and t.shape[:2] == (1, 12)
            # Store only the valid prefix. A native test poisons the remaining capacity.
            result[prefix + name] = t[0, :, :valid].transpose(0, 1).reshape(-1, 768).contiguous().cpu()
        calls += 1
        return output

    with torch.autocast("cuda", dtype=torch.bfloat16):
        tr.prefill(runner.model, prompt, audio, pos[:length], pos[:1500])
        with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
            for i in range(step - 1):
                tr.decode_token(runner.model, ids[i].view(1, 1), audio, pos[length+i:length+i+1], pos[:0])
            with patch.object(F, "scaled_dot_product_attention", capture):
                scores, _ = tr.decode_token(runner.model, ids[step-1].view(1, 1), audio,
                                            pos[length+step-1:length+step], pos[:0])
    assert calls == 12 and torch.equal(scores[0], fixture["logits"][step])
    print(path.stem, step, length + step, "valid self positions, logits reproduced", flush=True)


if __name__ == "__main__":
    torch.manual_seed(42)
    torch.backends.cuda.enable_cudnn_sdp(False)
    result = {}
    for mode, long_step, recording, step in (("int8", 124, 1274, 161), ("bf16", 85, 534, 101)):
        runner, _ = variant(mode)
        probe(runner, Path(f"build/m4/{mode}-long-1.safetensors"), long_step, result)
        probe(runner, Path(f"build/m4-probes/{mode}-{recording}.safetensors"), step, result)
        del runner
    save_file(result, "build/m4-attention.safetensors")
