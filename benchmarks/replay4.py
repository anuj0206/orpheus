"""Unprofiled timing controls over a known, nonterminating 64-step interval."""
import argparse
import json
import random
from statistics import median
from time import perf_counter

import torch

from profile4 import fixture, Runner, tr, STEPS, OUT

MODES = ["stock", "resident", "deferred", "forced"]


@torch.inference_mode()
def run(name, capacity):
    torch.manual_seed(42)
    torch.backends.cuda.enable_cudnn_sdp(False)
    runner = Runner()
    model = runner.model
    if capacity != 4096:
        model.decoder.setup_cache(1, max_seq_len=capacity, dtype=torch.bfloat16)
        model.cuda()
    decode = torch.compile(tr.decode_token, mode="reduce-overhead", fullgraph=True)
    ((pcm, prompt), _), meta = fixture(name)
    selected = meta["selected_ids"]
    first = 9 if len(selected) < 100 else 33
    ids = runner.tokenizer.encode(prompt) + selected
    left = len(prompt) + first
    right = left + STEPS
    assert right <= capacity and right < len(ids) and all(t != 1 and t < 2418 for t in ids[left:right])
    seq = torch.zeros(1, 4096, device="cuda", dtype=torch.long)
    seq[0, :len(ids)] = torch.tensor(ids, device="cuda")
    positions = torch.arange(4096, dtype=torch.int, device="cuda")
    empty = positions[:0]
    lengths = torch.tensor([len(prompt)], dtype=torch.int, device="cuda")
    ends = torch.tensor([4096], dtype=torch.int, device="cuda")
    device_errors = torch.zeros((), dtype=torch.bool, device="cuda")

    with torch.autocast("cuda", dtype=torch.bfloat16):
        xa = model.encoder(xa=runner.audio.log_mel(pcm[None].cuda()))
        tr.prefill(model, seq[:, :len(prompt)], xa, torch.arange(len(prompt), device="cuda"),
                   torch.arange(xa.shape[1], device="cuda"))

        def step(idx, mode):
            with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
                logits, _ = decode(model, x=seq[:, idx-1:idx], xa=xa,
                    x_input_pos=(torch.tensor([idx-1], device="cuda", dtype=torch.int)
                                 if mode=="stock" else positions[idx-1:idx]),
                    xa_input_pos=(torch.tensor([], device="cuda", dtype=torch.int)
                                  if mode=="stock" else empty))
            if mode == "forced":
                return
            bad = torch.isnan(logits).any()
            if mode == "deferred":
                device_errors.logical_or_(bad)
            else:
                assert not bad
            logits[:, 389] *= 1.05
            token = tr.recalculate_tok_ids(logits, logits.argmax(-1))
            if mode == "deferred":
                # Safe only for this checked span. No in-loop EOS or boundary handling.
                seq[:, idx] = token
            else:
                tr.update_seq_end_idxs_(next_tok_ids=token, seq=seq, eos_idxs=ends,
                                        prefix_lens=lengths, idx=idx)
                assert not all(v <= idx for v in ends)

        for idx in range(len(prompt)+1, left):
            step(idx, "forced")
        samples = {mode: [] for mode in MODES}
        rng = random.Random(42)
        for trial in range(10):
            for mode in rng.sample(MODES, len(MODES)):
                # A causal mask hides any later slots left from the previous replay.
                if mode != "forced":
                    seq[:, left:right].zero_()
                else:
                    seq[:, left:right] = torch.tensor(ids[left:right], device="cuda")
                torch.cuda.synchronize()
                t = perf_counter()
                for idx in range(left, right):
                    step(idx, mode)
                torch.cuda.synchronize()
                ms = 1000*(perf_counter()-t)/STEPS
                assert not device_errors.item()
                assert seq[0,left:right].tolist() == ids[left:right]
                if trial:
                    samples[mode].append(ms)
            if trial:
                print(name, trial, {k:round(v[-1],3) for k,v in samples.items()}, flush=True)
    result = dict(fixture=name, steps=STEPS, first=first, prompt=len(prompt), ms_per_token=samples,
                  median_ms={k:median(v) for k,v in samples.items()}, torch=torch.__version__,
                  gpu=torch.cuda.get_device_name(), encoder_bytes=xa.numel()*xa.element_size())
    suffix = "" if capacity == 4096 else f"-{capacity}"
    (OUT/f"{name}{suffix}-replay.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--fixture", default="long-1")
    parser.add_argument("--capacity", type=int, default=4096)
    OUT.mkdir(exist_ok=True, parents=True)
    args = parser.parse_args()
    run(args.fixture, args.capacity)
