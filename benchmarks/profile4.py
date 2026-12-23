"""Measure the real Aria batch-one loop. Only instrument a warmed trace slice."""
import argparse
import json
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import torch
from safetensors.torch import load_file

from file1 import Runner, tr

OUT = Path("build/experiment4")
STEPS = 64


def fixture(name):
    base = Path("build/compiled") / name
    meta = json.loads(base.with_suffix(".json").read_text())
    pcm = load_file(base.with_suffix(".safetensors"))["pcm"]
    prompt = [tuple(v) if isinstance(v, list) else v for v in meta["prompt"]]
    return ((pcm, prompt), 0), meta


def check(seq, meta):
    assert json.loads(json.dumps(seq)) == meta["raw"], "Generated sequence changed"


def capture(runner, task, meta):
    first = 9 if len(meta["selected_ids"]) < 100 else 33
    decode, adjust, update = tr.decode_token, tr.recalculate_tok_ids, tr.update_seq_end_idxs_
    count = 0
    nv = torch.cuda.nvtx
    runtime = torch.cuda.cudart()

    def marker(fn, name):
        def call(*args, **kwargs):
            if first <= count < first + STEPS:
                with nv.range(name):
                    return fn(*args, **kwargs)
            return fn(*args, **kwargs)
        return call

    def step(*args, **kwargs):
        nonlocal count
        count += 1
        if first < count <= first + STEPS:
            nv.range_pop()
        if count == first + STEPS:
            torch.cuda.synchronize()
            runtime.cudaProfilerStop()
        if count == first:
            torch.cuda.synchronize()
            runtime.cudaProfilerStart()
        if first <= count < first + STEPS:
            nv.range_push("iteration")
            with nv.range("decoder"):
                return decode(*args, **kwargs)
        return decode(*args, **kwargs)

    with patch.object(tr, "decode_token", step), \
         patch.object(tr, "recalculate_tok_ids", marker(adjust, "adjust")), \
         patch.object(tr, "update_seq_end_idxs_", marker(update, "update")):
        seq = runner.process(task)
    check(seq, meta)
    assert count == len(meta["selected_ids"])-1 and count >= first + STEPS
    print("Trace output verified", count, flush=True)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--capture", action="store_true")
    parser.add_argument("--fixture", default="long-1")
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True, parents=True)
    torch.manual_seed(42)
    torch.backends.cuda.enable_cudnn_sdp(False)
    tr.tqdm = lambda it, **kwargs: it
    runner = Runner()
    tr.decode_token = torch.compile(tr.decode_token, mode="reduce-overhead", fullgraph=True)
    task, meta = fixture(args.fixture)
    check(runner.process(task), meta)
    if args.capture:
        capture(runner, task, meta)
        return
    times = []
    for i in range(5):
        torch.cuda.synchronize()
        start = perf_counter()
        seq = runner.process(task)
        torch.cuda.synchronize()
        times.append(1000*(perf_counter()-start))
        check(seq, meta)
    report = dict(fixture=args.fixture, prompt=len(meta["prompt"]),
                  selections=len(meta["selected_ids"]), window_ms=times)
    print(report)
    (OUT/f"{args.fixture}.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
