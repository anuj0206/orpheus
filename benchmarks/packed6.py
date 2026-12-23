"""Weight-only batch-one decoder projections for Experiment 6."""
import ctypes as ct
from pathlib import Path

import torch
from torch import nn

from file1 import Runner
from gemv5 import pack, check

OUT = Path("build/experiment6")
LIB = ct.CDLL(str(OUT/"gemv.so"))
LIB.run.argtypes = [ct.c_int]*3+[ct.c_void_p]*5


@torch.library.custom_op("aria6::project", mutates_args=(), device_types="cuda")
def project(x: torch.Tensor, w: torch.Tensor, scales: torch.Tensor, bits: int,
            rows: int) -> torch.Tensor:
    k = x.shape[-1]
    assert x.shape == (1,1,k) and x.dtype == scales.dtype == torch.float32
    assert bits in (4,8) and w.nbytes == rows*k*bits//8 and scales.numel() == rows*k//128
    assert all(a.is_contiguous() and a.device == x.device for a in (x,w,scales))
    out = x.new_empty((1,1,rows))
    check(LIB.run(bits,rows,k,w.data_ptr(),x.data_ptr(),out.data_ptr(),scales.data_ptr(),
                  torch.cuda.current_stream().cuda_stream))
    return out


@project.register_fake
def fake(x, w, scales, bits, rows):
    return x.new_empty((1,1,rows))


class Packed(nn.Module):
    def __init__(self, layer, bits):
        super().__init__()
        assert layer.bias is None
        self.bits = bits
        self.rows, self.k = layer.weight.shape
        w, _, scale, reference = pack(layer.weight, None, bits)
        self.register_buffer("w", w)
        self.register_buffer("scale", scale)
        assert torch.equal(reference, self.unpack())
        x = torch.randn((1,1,self.k), device=w.device)
        y = project(x,w,scale,bits,self.rows)
        torch.testing.assert_close(y.double(), x.double() @ reference.double().T,
                                   rtol=2e-4, atol=1e-4)

    def unpack(self):
        q = self.w
        if self.bits == 4:
            q = torch.stack((q & 15, q >> 4), dim=-1).reshape(-1,128).float()-7
        return (q.float()*self.scale).view(self.rows,self.k)

    def forward(self,x):
        if x.shape[1] != 1:
            # Multi-token prompt only. No persistent unpacked weights.
            return nn.functional.linear(x,self.unpack())
        return project(x.float().contiguous(), self.w, self.scale,
                       self.bits, self.rows).bfloat16()


def variant(mode):
    runner = Runner()
    size = 0
    for block in runner.model.decoder.blocks:
        for parent, key in ((block.attn,"combined_qkv"), (block.mlp,"0"), (block.mlp,"2")):
            layer = getattr(parent,key)
            if mode in ("int8","int4"):
                layer = Packed(layer,int(mode[-1]))
                setattr(parent,key,layer)
            elif mode == "bf16":
                layer.bfloat16()
            else:
                assert mode == "stock"
            size += sum(x.nbytes for x in layer.state_dict().values())
    return runner, size
