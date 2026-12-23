# Experiment 5 · What limits Aria's batch-one decoder?

**Prioritize BF16 storage for the decoder's QKV and MLP matrices.** These projections already sustain 93–95% of peak DRAM throughput in the sampled stock kernels. Storing fewer bytes improved complete transcription speed without requiring custom projection kernels. Keep FP32 as the comparison path and confirm quality on the Experiment 3 validation set before choosing a default.

## Free-running transcription

| PCM duration | Stock compiled | BF16 storage | Speedup | BF16 throughput |
| --- | ---: | ---: | ---: | ---: |
| 4 s | 329 ms | 298 ms | 1.10× | 13.42× real time |
| 45 s | 6.849 s | 5.885 s | 1.16× | 7.65× real time |

Only the combined self-attention QKV and two MLP matrices in each of six decoder blocks were converted, totaling 38,928,384 parameters. Their raw storage fell from 148.5 to 74.25 MiB. Both variants used the upstream compiled decoder with BF16 autocast, with none of the custom CUDA kernels below. We alternated execution order across four timed passes per model after warm-up. Each pass starts with preloaded PCM and ends with stitched events as in Experiment 1. The two clips share an opening. They establish a local performance comparison, not independent evidence of accuracy.

Stock hashes matched Experiment 1. Within each mode every timed pass reproduced its warm-up hash. The short outputs were identical. In the longer recording, all 371 attacks agreed on pitch, timestamp and velocity when paired by pitch and occurrence. One of 371 releases shifted by 10 ms. All 17 pedal events agreed. This is output agreement with stock, not ground-truth scoring.

**Decision.** Keep the GPU-side token loop and active-length attention from Experiment 4 as priorities. Use BF16 storage as the next baseline alongside them. Test INT8 on complete sequences before considering INT4. Do not multiply these speedups together without measuring the combined implementation.

## Hardware measurements

Nsight Compute 2025.1.1 profiled seven kernels in the warmed compiled decoder on an RTX 4050 Laptop GPU under WSL. The full segment still matched the saved sequence from Experiment 1. The first three projection kernels below each read almost exactly **four bytes per weight**, despite BF16 autocast. The generated Inductor code for the MLP also shows FP32 input pointers. For example, expansion read 9,452,800 bytes for a 3072 × 768 matrix with 9,437,184 bytes of FP32 weights.

| Kernel in the first block | µs | DRAM GB/s | Peak DRAM % | L2 hit % | Occupancy % | SM throughput % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| QKV, mm_1 | 39.1 | 181.0 | 94.5 | 2.2 | 83.4 | 73.7 |
| MLP expansion, mm_16 | 52.0 | 181.7 | 94.9 | 1.9 | 82.6 | 85.9 |
| MLP contraction, mm_17 | 52.8 | 178.8 | 93.3 | 3.1 | 94.8 | 58.9 |
| Self scores, bmm_3 | 24.9 | 173.7 | 90.7 | 34.2 | 71.7 | 68.5 |
| Self value reduction, bmm_5 | 24.6 | 171.0 | 89.4 | 36.7 | 72.6 | 31.7 |
| Cross scores, bmm_10 | 8.7 | 154.4 | 80.7 | 45.6 | 78.7 | 48.6 |
| Cross value reduction, bmm_12 | 16.4 | 51.0 | 26.6 | 66.0 | 50.6 | 46.5 |

All seven reported zero tensor-pipe instructions. This applies only to these sampled batch-one kernels. Each projection averaged 16 L1 global-load sectors per request, consistent with wide loads. That ratio alone cannot establish coalescing efficiency. The stronger evidence is the close agreement between DRAM bytes and matrix sizes, low L2 reuse and high sustained DRAM throughput. The cross-attention value reduction deserves separate analysis before attributing its cost to bandwidth.

Nsight captured one launch per kernel with multiple counter passes, ordinary cache behavior and unlocked clocks. These are samples, not distribution estimates. Use Experiment 4 for relative time across all blocks. The profiler was absent from the following timing runs.

## CUDA microbenchmarks

Median µs per projection, lower is better. The specialized kernel assigns one warp to each output row, accumulates in FP32 and reduces with warp shuffles.

| Weight storage and implementation | QKV | Expand | Contract |
| --- | ---: | ---: | ---: |
| cuBLAS SGEMV | 49.97 | 52.39 | 52.60 |
| Custom FP32 | 39.55 | 52.13 | 52.54 |
| cuBLAS BF16 GEMM, one column | 22.44 | 28.21 | 28.14 |
| Custom BF16 | 20.65 | 27.07 | 27.18 |
| Custom INT8 | 11.58 | 14.86 | 15.07 |
| Custom packed INT4 | 7.57 | 9.25 | 9.27 |

The FP32 QKV kernel beat SGEMV but matched Aria's existing Triton kernel. The custom BF16 kernel retains FP32 activations while cuBLAS BF16 rounds both inputs. The integer kernels use symmetric per-128-weight scaling with one FP32 scale and unpack in the kernel. Relative to FP32, weight traffic alone permits approximately 2×, 3.88× and 7.53× speedups for BF16, INT8 and INT4 if bandwidth stays constant. Expansion actually sped up 1.93×, 3.51× and 5.64×. These ratios do not apply to a full decoder.

The test uses the first decoder layer's actual weights and the final prompt vector for each operation from an eager prefill of long-1. Each CUDA graph rotates through 32 separately allocated matrix copies to limit hot-cache bias. Each of 15 timed samples per mode measures six graph replays after four discarded rounds. Order is shuffled per round with seed 42. Effective GB/s in the timing JSON counts weight and scale bytes only. Every output row of every copy was checked against an FP64 calculation using that mode's reconstructed inputs, with absolute tolerance 0.0001 plus relative tolerance 0.0002.

**Approximation error is separate from implementation correctness.** Against original FP32 outputs, custom BF16 relative L2 error ranged from 0.09% to 0.20%, INT8 from 0.33% to 0.75%, and INT4 from 6.00% to 14.30%. These are three vectors from a single layer. Neither integer mode was used to generate a transcript.

## Reproduce

Use the existing Experiment 1 WSL environment and compiled fixtures, CUDA 12.8 nvcc, Nsight Compute with counter access and the pinned upstream checkout. The measured cuBLAS version integer was 120405. Run from the repository root.

~~~bash
source ~/aria-bench1/bin/activate
bash benchmarks/counters5.sh
/usr/local/cuda/bin/nvcc -std=c++17 -O3 -arch=sm_89 --shared -Xcompiler=-fPIC --cudart shared benchmarks/gemv5.cu -lcublas -o build/experiment5/gemv.so
python benchmarks/gemv5.py
python benchmarks/storage5.py
python benchmarks/analyze5.py
~~~

The raw profiler report and binary stay in build/experiment5. See [counter values](results5/counters.json), [projection trials and errors](results5/gemv.json) and [transcription trials](results5/storage.json).
