"""Time complete free generation and save raw validation events for CPU scoring."""
import argparse
import json
from time import perf_counter

import torch

from file1 import inputs, tr, digest
from packed6 import variant, OUT
from run3 import IDS, audio, load, events, save

MODES = ["stock","bf16","int8","int4"]


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--trace", choices=["int8","int4"])
    args = parser.parse_args()
    torch.manual_seed(42)
    torch.set_num_threads(3)
    torch.backends.cuda.enable_cudnn_sdp(False)
    tr.tqdm = lambda it, **kw: it
    tr.decode_token = torch.compile(tr.decode_token,mode="reduce-overhead",fullgraph=True)
    clips = inputs()
    if args.trace:
        runner, _ = variant(args.trace)
        warm = runner.run("short", clips["short"], OUT)
        torch.cuda.cudart().cudaProfilerStart()
        row = runner.run("short", clips["short"], OUT)
        torch.cuda.cudart().cudaProfilerStop()
        assert warm["sha256"] == row["sha256"]
        print(args.trace, row["tokens"], row["sha256"])
        return

    runners = {}
    results = {}
    for mode in MODES:
        runner,size = variant(mode)
        runners[mode] = runner
        results[mode] = dict(weight_bytes=size, clips={}, validation={})
        for name in ("short","long"):
            row = runner.run(name,clips[name],OUT)
            print("warm",mode,name,row["seconds"],row["tokens"],flush=True)
            if mode in ("stock","bf16"):
                prior = json.loads(open("benchmarks/results5/storage.json").read())
                assert prior["clips"][name][mode]["sha256"] == row["sha256"]
            results[mode]["clips"][name] = dict(notes=row["notes"],tokens=row["tokens"],
                                                sha256=row["sha256"],seconds=[])
        save(OUT/"runs.json",results)
    for r in range(4):
        for mode in MODES[r:]+MODES[:r]:
            for name in ("short","long"):
                row = runners[mode].run(name,clips[name],OUT)
                data = results[mode]["clips"][name]
                assert data["sha256"] == row["sha256"]
                data["seconds"].append(row["seconds"])
                print(r,mode,name,round(row["seconds"],3),flush=True)
            save(OUT/"runs.json",results)
    for r,i in enumerate(IDS):
        pcm = audio(load(i),30000)
        for mode in MODES[r%4:]+MODES[:r%4]:
            runner = runners[mode]
            torch.cuda.synchronize()
            start = perf_counter()
            seq = runner.process(((pcm,[runner.tokenizer.bos_tok]),0))
            torch.cuda.synchronize()
            duration = perf_counter()-start
            results[mode]["validation"][i] = dict(seconds=duration, tokens=len(seq),
                limit=len(seq)>=4095, sha256=digest(seq), events=events(seq))
            print(i,mode,len(seq),round(duration,3),flush=True)
        save(OUT/"runs.json",results)


if __name__ == "__main__":
    main()
