# GPU portability and autotuning audit

**Deferred for hardware autotuning.** Resume with the ordered score grid experiment below. Keep the current production dispatch in place until a candidate passes numerical, musical and paced latency checks. The [proposed tuning policy](#proposed-tuning-policy) records the calibration, caching and cross-device validation plan.

**Start with single-token attention, then prompt attention and encoder GEMMs.** A GPU with no matching name in Orpheus currently misses several fast paths. On the same RTX 4050 Laptop GPU, the generic policy took 28.48 ms on the first INT8 live update and 741.16 ms on a long offline window. Production took 23.08 ms and 516.17 ms respectively. These comparisons measure the policy on one machine. They cannot predict which settings win on another GPU.

[Aggregate measurements](hardware.jsonl) · [Profiler](pipeline.cpp) · [Runner](hardware_run.ps1) · [Audit](hardware_score.py) · [Dispatch](../../src/inference/decoder.cpp)

## Which optimizations matter?

Use four plans on one GPU with the same model, prompts, PCM, graph buckets, stop conditions and polling. Rotate their order each repetition. The generic plan uses today's fallback for an unrecognized BF16-capable GPU, including compensated live encoder and prompt cross-attention. Each successive column adds one set of optimizations.

| Median wall time, ms | Generic | + ordered single-token attention | + multi-row attention | Production |
|---|---:|---:|---:|---:|
| INT8 live first update | 28.48 | 27.88 | 24.01 | 23.08 |
| BF16 live first update | 30.60 | 28.99 | 24.96 | 24.23 |
| INT8 offline short | 193.19 | 172.12 | 142.07 | 141.56 |
| INT8 offline long | 741.16 | 556.45 | 514.79 | 516.17 |
| BF16 offline short | 228.05 | 196.85 | 168.80 | 166.69 |
| BF16 offline long | 900.76 | 727.24 | 664.38 | 664.68 |

* **Single-token attention** uses the ordered split for cross-attention and self-attention buckets of 256 and above. It saved 183.43 ms in the median paired INT8 long-window comparison. All checked token sequences matched generic in both precisions.
* **Multi-row attention** adds compensated prompt self-attention for live and ordered tiling for all three offline attention sites. It provided the largest live gain among the changes tested. All INT8 first updates matched generic. One BF16 input (793) changed tokens in all four repetitions. The archived M8.3 comparison also changed that input's tokens while preserving its first published interval. Longer M8.3 feedback tests found [real event differences](m83.md). Treat this as a quality choice requiring explicit validation. Offline outputs matched generic on both fixtures.
* **Production** adds the M8.4 packed cuBLASLt plan for live. All samples matched the preceding column. The last two columns run the same kernels offline, giving a check on timing variation. See [M8.4](m84.md) for the larger rolling comparison.

Each live column includes four repetitions of the first update from each of 12 clips, using 50 ms updates with 100 ms lookahead. Each offline row uses four repetitions of one fixture. Each decoder has a private workspace. One warmup per case precedes wall measurements, with a separate replay for stage timings. The first decoder can pay one-time library startup costs. These setup times cannot determine the best startup policy. No new production choices were made by the audit.

### Where time goes

| Production INT8 stage | First live update, median ms | Long offline window, median ms |
|---|---:|---:|
| Frontend | 1.52 | 1.54 |
| Convolutions | 0.76 | 0.73 |
| Six encoder blocks | 10.41 | 61.57 |
| Decoder cross-attention cache setup | 1.40 | 1.35 |
| Prompt processing | 4.61 | 22.97 |
| Subsequent decoding | 2.50 | 427.38 |

Stage medians from the instrumented calls need not add to the median wall time. The live measurements begin at prepared PCM and end at the decoder result. Input capture, resampling, lookahead, display and MIDI output are outside this timer. For the surrounding file path, the earlier [M8.3 file run](m83.jsonl) measured 967 ms for input and 89 ms for MIDI across 15,828 ms of wall time on 12 files. Recheck those CPU costs on less powerful hosts.

## Hardware dependencies

The test GPU has 20 streaming multiprocessors (SMs), 65,536 registers and 100 KiB shared memory per SM, a 24 MiB L2 cache and a 96-bit memory bus. It exposes 99 KiB of opt-in shared memory per block. Production INT8 used 199,515,648 model bytes and reported 179,345,364 workspace bytes. CUDA context, library internals and driver allocations are additional.

Two separate warmed Nsight Systems traces recorded 1,090 kernel launches for live prefix 1159 and 61,078 for the long INT8 window. Shares below use summed kernel durations from a single trace. They exclude idle time, host work and copies. The register and launch counts describe this build. They are not measurements of achieved occupancy.

| Area | Current assumption and observed cost | What to do on another GPU |
|---|---|---|
| [Build](../../CMakePresets.json) and [runtime](../../src/runtime/device.hpp) | The default build targets the visible GPU. Dense projections require compute capability 8.0+ and BF16. The Tensor Core path also checks compiled code capability. The caller's current CUDA device supplies the properties. | Ship tested architecture images and a compatible PTX fallback. Verify the compiled kernels can run before choosing candidates. Report unsupported devices explicitly. An AMD or CPU backend would be a separate project. |
| [Device policy](../../src/inference/decoder.cpp) | Three decisions depend on SM 8.9 and the exact RTX 4050 Laptop GPU name. They control offline multi-row attention, live prompt self-attention and tuned GEMMs, and the full bucketed single-step graph path. | Keep the measured preset as a known-good starting point. Use capabilities to filter candidates and timings to choose among them. A shared architecture number does not imply the same best launch. |
| [Single-token attention](../../src/cuda/kernels/attention.cu) | Eight score blocks per head give 96 blocks, then 12 blocks finish the reduction. The score and finish kernels took 12.6% and 19.1% of the long trace. A 12-block grid can occupy at most 12 SMs concurrently, even on a much larger GPU. | Compare reference versus ordered per history bucket. Vary independent score blocks per head while keeping the 32-lane dot and final reduction order fixed. The finish kernel needs a separately validated redesign to use more than one block per head. |
| [Tiled attention](../../src/cuda/kernels/tiled.cu) | Compensated 64×64 tiles use 128 threads, 163 registers per thread and 18 KiB shared memory. They consumed 18.4% of the live trace. Ordered tiles use four rows, 256 threads and 124–125 registers per thread in the long trace. Ordered attention already checks opt-in shared memory for long keys and can fall back. | Check registers, shared memory and valid dimensions. Test tile shapes separately by attention site and causal length. Keep ordered and compensated in distinct accuracy policies. Do not silently substitute uncompensated arithmetic. |
| [Encoder projections](../../src/ops/encoder_gemm.cpp) | Live uses cuBLASLt 130800 algorithm 21, tile 64×64 and 32×6 stages, contingent on weight layout, alignment and zero workspace. The contraction stays on cuBLAS. | Requery supported candidates per library, shape, strides and precision. Compare separate and packed QKV on actual embeddings. Rank finalists on whole updates. Avoid built-in GELU and keep CUTLASS experimental. |
| [Decoder projections](../../src/cuda/kernels/projection.cu) | INT8 GEMV runs one warp per output and four warps per block. It took 23.7% of long-window kernel time with 192–768 blocks. Multi-row prompts unpack to BF16 before cuBLAS. | Try 2, 4 and 8 warps per block per output shape. Preserve the 128-weight scale groups and accumulation order. Compare unpacking with persistent BF16 prompt weights only when memory permits. |
| [Frontend](../../src/ops/audio.cpp) and [convolution](../../src/ops/encoder.cpp) | cuFFT calculates workspace on each device. Windowing, mel preprocessing and three-frame patch packing use fixed dimensions. The frontend plus convolution cost about 2.3 ms live. | Retain library planning and reuse scratch. Profile packing and memory traffic before adding variants. Sample rate, windows, tables and timestamp units belong to the model contract. |
| [Pointwise](../../src/cuda/kernels/pointwise.cu) and [selection](../../src/cuda/kernels/select.cu) | Many launches use 256 threads. Layer normalization and the Aria selector have order-sensitive reductions. Selection took 0.4% of long-window kernel time. | Elementwise block sizes are candidates. Keep normalization, logit selection and rounding fixed until separately audited. |
| [Graphs](../../src/inference/decoder.hpp), memory and [session](../../src/session/live.cpp) | Six full buckets from 128 to 4,096 use stable addresses and a full KV allocation. Polling is every four live or 16 offline choices. CPU scheduling and driver overhead affect the best policy. | Select kernels before capture. Compare cold and warm runs separately. Bound persistent storage by available memory. Recheck polling and catch-up on paced audio, keeping user lookahead and update settings unchanged. |

## Proposed tuning policy

1. **Pick a safe plan immediately.** Keep the current tested preset and generic fallback. Resolve the user's live or offline quality policy first. Check the CUDA architecture, actual compiled kernel attributes, memory budget, legal layouts, alignment and cuBLASLt support. Skip unsupported candidates. Keep real CUDA execution errors visible.
2. **Measure a short list once.** Offer explicit calibration before capture or between sessions. Use bundled synthetic tensors for screening and deterministic PCM and prompt fixtures for pipeline validation. Keep microphone data out of the cache. Start with reference and ordered step attention for cross-attention and each existing self-attention bucket. Next try compatible prompt variants and two or three cuBLASLt finalists per shape. Time score and finish together. Warm up, interleave contenders and repeat close results.
3. **Validate more than speed.** Preserve the chosen math and precision. Check intermediate values, exact tokens, published events and pedal behavior against that device's baseline. A changed token disqualifies an automatic switch and goes to review. Compare medians and paired gains, p95/p99, missed 50 ms updates, setup time and memory. Use longer paced replays for tail decisions. Four samples per offline case cannot establish tail behavior. Retain the existing path on a tie or a regression.
4. **Cache and capture.** Store versioned candidate names and checked parameters locally. Key on device UUID, capabilities, GPU resources, CUDA driver/runtime and library versions, engine build, model layout, precision, workload and quality policy. Include the graph layout, operation shape and history bucket in each record. Revalidate support at load. Rebuild descriptors and capture the final graph set once. Never serialize graph handles, pointers or opaque library objects. Invalidate stale entries and allow a manual reset.
5. **Validate on real hardware.** Collect the same report on a second SM 8.9 GPU with more SMs, then on other supported architecture generations. Test laptop power modes separately. Compare the best candidate against the safe plan on each physical machine. No timing on this laptop establishes another device's winner.

The smallest useful first experiment is the ordered score grid. Try 2, 4, 8 and 16 blocks per head for cross-attention and each self bucket alongside the unsplit reference. The existing ordered kernel hardcodes eight. Its score writers work independently, so the experiment can vary the grid without changing how a score or final sum is computed. This is distinct from the earlier partial-softmax split, which reordered floating-point additions. Keep the 256-thread finish reduction fixed, verify bitwise outputs and rerun rolling parity before considering deployment.

## Reproducing the profile

The [development environment](../../docs/development.md) needs both prepared models, the M4 and M6 short and long fixtures and the 12 local Experiment 3 controls for the live prefixes. The benchmark uses four resident decoders sharing one model to rotate execution order. Its total memory use is higher than a single session. With the tested CUDA build, graph policy, driver and operating power mode, run the following from the repository root.

~~~powershell
cmake --preset release -DORPHEUS_PROFILE_DECODER=ON
cmake --build --preset release --target orpheus-pipeline
.\benchmarks\native\hardware_run.ps1 -Driver 582.05 -Power Balanced -Python .\.venv\Scripts\python.exe -Traces
~~~

Set the driver and power labels for the actual machine. The optional `-Traces` requires Nsight Systems on PATH and profiler support enabled at configure time. Omit that switch for the stage-only audit. The measured revision is `87e0843`. Pass `-ReduceOnly -Revision 87e0843` to reduce the existing local logs. The runner stores the report at `build/hardware/hardware.jsonl`. Only aggregates are checked in.

These results cover one RTX 4050 Laptop GPU on Windows with uncontrolled clocks. The probe changes software dispatch on that GPU. It does not emulate another device's bandwidth, SM count or caches. Kernel traces report resource counts for the two measured inputs and may include tracing overhead. The report is a design proposal and measurement tool. Calibration and persistent tuning are future work.
