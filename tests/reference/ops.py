"""Generate independent, per-operation oracles from the 439-token Experiment 1 prompt."""
import argparse
import json
from pathlib import Path
import sys

import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "upstream"))
from amt.tokenizer import AmtTokenizer


def attention(q, k, v, causal):
    def split(x):
        return x.float().reshape(-1, 12, 64).transpose(0, 1)
    # Math SDPA on FP32 versions of the BF16 inputs. Native storage rounds once.
    with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
        y = F.scaled_dot_product_attention(split(q), split(k), split(v), is_causal=causal)
    return y.transpose(0, 1).reshape(-1, 768).bfloat16()


@torch.inference_mode()
def generate(args):
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    prefix = args.fixture
    prompt = json.loads(prefix.with_suffix(".json").read_text())["prompt"]
    ids = AmtTokenizer().encode([tuple(p) if isinstance(p, list) else p for p in prompt])
    if len(ids) != 439:
        raise ValueError("expected the 439-token long-1 prompt")
    encoder = load_file(prefix.with_suffix(".safetensors"), device="cuda")["encoder"][0]
    packed = load_file(args.int8, device="cuda")
    dense = load_file(args.bf16, device="cuda")
    x = packed["decoder.token_embedding.weight"][ids] + packed["decoder.positional_embedding"][:len(ids)]
    block = "decoder.blocks.0."
    norm = F.layer_norm(x, (768,), packed[block+"attn_ln.weight"], packed[block+"attn_ln.bias"])

    def unpack(name):
        scale = packed[name+".scales"].reshape(-1, 1)
        w = packed[name+".weight"]
        return (w.view(-1, 128).float() * scale).view_as(w)

    qkv = unpack(block+"attn.combined_qkv").bfloat16()
    projected = F.linear(norm.bfloat16(), qkv)
    q, k, v = projected.chunk(3, 1)
    a = attention(q, k, v, True)
    cross = block + "cross_attn."
    ck = F.linear(encoder.bfloat16(), packed[cross+"key.weight"].bfloat16())
    cv = F.linear(encoder.bfloat16(), packed[cross+"value.weight"].bfloat16())
    cq = F.linear(norm.bfloat16(), packed[cross+"query.weight"].bfloat16())
    mlp = F.linear(norm.bfloat16(), unpack(block+"mlp.0").bfloat16())
    activated = F.gelu(mlp)
    out = {
        "ids": torch.tensor(ids, dtype=torch.float32),
        "kv": torch.stack([k,v]).view(2, len(ids), 12, 64).transpose(1,2).reshape(24, -1),
        "kv_last": torch.stack([k[-1],v[-1]]).reshape(24, 64),
        "encoder": encoder.bfloat16(),
        "embed": x, "norm": norm, "cast": norm.bfloat16(), "qkv": projected,
        "unpacked": qkv, "self": a, "residual": x + a,
        "cross_q": cq, "cross_k": ck, "cross_v": cv, "cross": attention(cq, ck, cv, False),
        "mlp": mlp, "gelu": activated,
        "down": F.linear(activated, unpack(block+"mlp.2").bfloat16()),
        "vocab": F.linear(norm[-1:].bfloat16(), packed["decoder.output.weight"].bfloat16())
    }
    # Reuse the same real activation probes across layers to isolate each weight.
    for layer in range(6):
        for suffix in ("attn.combined_qkv", "mlp.0", "mlp.2"):
            name = f"decoder.blocks.{layer}.{suffix}"
            row = activated[-1:] if suffix == "mlp.2" else norm[-1:]
            out["int8."+name] = F.linear(row.double(), unpack(name).double()).float()
            out["bf16."+name] = F.linear(row.bfloat16(), dense[name+".weight"])
    save_file({k: v.contiguous().cpu() for k, v in out.items()}, args.output)
    print(f"Saved {len(out)} tensors to {args.output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--fixture", type=Path, default=Path("build/compiled/long-1"))
    parser.add_argument("--int8", type=Path, default=Path("build/piano-int8.safetensors"))
    parser.add_argument("--bf16", type=Path, default=Path("build/piano-bf16.safetensors"))
    parser.add_argument("--output", type=Path, default=Path("build/m3.safetensors"))
    generate(parser.parse_args())
