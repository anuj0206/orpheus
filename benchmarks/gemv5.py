"""CUDA graph timing with rotating copies of real layer-0 matrices."""
import ctypes as ct
import json
import random
from pathlib import Path
from statistics import median

import torch
from safetensors.torch import load_file

ROOT = Path("build/experiment5")
N = 32
MODES = {0:"sgemv", 1:"cublas_bf16", 32:"warp_float",
         16:"warp_bf16", 8:"warp_int8", 4:"warp_int4"}


def inputs():
    from profile4 import Runner, fixture, tr

    runner = Runner()
    block = runner.model.decoder.blocks[0]
    result = {}
    def hook(key):
        def capture(layer, args):
            result[key] = (layer.weight.detach(), args[0][0,-1].float().clone())
        return capture
    for k, layer in [("qkv",block.attn.combined_qkv), ("expand",block.mlp[0]),
                     ("contract",block.mlp[2])]:
        layer.register_forward_pre_hook(hook(k))
    ((_, prompt), _), _ = fixture("long-1")
    xa = load_file("build/compiled/long-1.safetensors")["encoder"].cuda()
    tokens = torch.tensor([runner.tokenizer.encode(prompt)],device="cuda")
    with torch.autocast("cuda",dtype=torch.bfloat16):
        tr.prefill(runner.model,tokens,xa,torch.arange(tokens.shape[1],device="cuda"),
                   torch.arange(xa.shape[1],device="cuda"))
    return result


def pack(w, x, mode):
    if mode in (0,32):
        return w,x,None,w
    if mode in (1,16):
        return w.bfloat16(),x.bfloat16() if mode==1 else x,None,w.bfloat16().float()
    groups = w.view(-1,128)
    limit = (1 << (mode-1))-1
    scale = groups.abs().amax(1,keepdim=True).clamp_min(1e-12)/limit
    quant = (groups/scale).round().clamp(-limit,limit).to(torch.int8)
    ref = (quant.float()*scale).view_as(w)
    if mode == 4:
        u = (quant+7).to(torch.uint8)
        quant = u[:,::2] | (u[:,1::2]<<4)
    return quant.contiguous(),x,scale,ref


def check(status):
    if status:
        raise RuntimeError(f"CUDA or cuBLAS error {status}")


def measure(lib, stream, w, x):
    m,k = w.shape
    assert w.is_contiguous() and w.dtype == x.dtype == torch.float32
    reference = w.double() @ x.double()
    graphs, storage, report = {}, [], {}
    for mode, label in MODES.items():
        weights, vector, scale, approx = pack(w,x,mode)
        ref = approx.double() @ vector.double()
        copies = weights.reshape(-1).repeat(N,1)
        scales = scale.reshape(-1).repeat(N,1) if scale is not None else None
        y = torch.empty(N,m,device="cuda")
        storage.append((copies,vector,scales,y))
        args = [(mode,m,k,copies[j].data_ptr(),vector.data_ptr(),y[j].data_ptr(),
                 scales[j].data_ptr() if scales is not None else None,stream.cuda_stream)
                for j in range(N)]
        for a in args:
            check(lib.run(*a))
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph,stream=stream):
            for a in args:
                check(lib.run(*a))
        y.zero_()
        graph.replay()
        torch.testing.assert_close(y.double(),ref.expand_as(y),rtol=2e-4,atol=1e-4)
        graphs[label] = graph
        report[label] = dict(weight_bytes=weights.nbytes+(0 if scale is None else scale.nbytes),
                             max_impl_error=(y.double()-ref).abs().max().item(),
                             relative_l2_error=((y[0]-reference).norm()/reference.norm()).item(),
                             us=[])
    rng = random.Random(42)
    for trial in range(19):
        for label in rng.sample(list(graphs),len(graphs)):
            a,b = torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
            graphs[label].replay()
            a.record()
            for _ in range(6):
                graphs[label].replay()
            b.record()
            b.synchronize()
            if trial >= 4:
                report[label]["us"].append(a.elapsed_time(b)*1000/(6*N))
    for r in report.values():
        r["median_us"] = median(r["us"])
        r["effective_GB_s"] = r["weight_bytes"]/r["median_us"]/1000
    return dict(shape=[m,k],results=report)


@torch.inference_mode()
def main():
    torch.backends.cuda.enable_cudnn_sdp(False)
    lib = ct.CDLL(str(ROOT/"gemv.so"))
    lib.init.argtypes = [ct.c_void_p]
    lib.run.argtypes = [ct.c_int]*3+[ct.c_void_p]*5
    data = inputs()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.default_stream())
    check(lib.init(stream.cuda_stream))
    result = dict(gpu=torch.cuda.get_device_name(), torch=torch.__version__,
                  cublas=lib.version(), copies=N, projections={})
    with torch.cuda.stream(stream):
        for name, (w,x) in data.items():
            r = measure(lib,stream,w,x)
            result["projections"][name] = r
            print(name, {k:round(v["median_us"],2) for k,v in r["results"].items()}, flush=True)
    check(lib.finish())
    (ROOT/"gemv.json").write_text(json.dumps(result,indent=2)+"\n")


if __name__ == "__main__":
    main()
