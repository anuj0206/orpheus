# Experiment 4 · Where each decoder step spends time

**First test a GPU-resident token loop with bounded stopping, then attention over the valid prefix.** On the 439-token prompt, changing how the host checks and writes tokens saved more time than shrinking the attention cache. The largest GPU kernel family was the feed-forward network. Its entire measured cost was smaller than the saving from the loop experiment.

## Unprofiled timing

Median milliseconds per generated step over nine randomized-order repetitions, one warm-up per mode. Every repetition processes the same 64 steps. The two columns use independent Experiment 1 fixtures. The control rows are diagnostics.

| Loop | 439-token prompt | 1-token prompt |
| --- | ---: | ---: |
| Stock replay, 4,096 slots | 3.227 | 3.577 |
| Positions already on GPU | 3.182 | 3.977 |
| Resident positions, deferred checks and direct token write | 2.478 | 2.679 |
| Forced tokens, decoder only | 1.933 | 1.953 |
| Stock replay, 1,024 slots | 2.920 | 2.903 |
| Resident positions, deferred checks and direct write, 1,024 slots | 2.179 | 2.144 |
| Forced tokens, decoder only, 1,024 slots | 1.628 | 1.608 |

The longer prompt saw a **23% reduction** from the deferred loop and **32% combined**. Short-prompt host timings were noisy, with stock trials ranging from 3.13 to 4.93 ms. Treat small differences such as position creation cautiously. Cache sizes were run in separate processes. Full unprofiled process_segments medians including frontend and prefill were 1.669 s for 499 selections and 309 ms for 85 selections.

The stock replay reproduces upstream token math, checks and sequence updates on a known interior span. It excludes prefill, setup and final conversion. The deferred variant still chooses each next token autoregressively with Aria's pedal bias and probability adjustment. It accumulates NaN flags on device, writes the token directly and omits per-step termination checks. The spans are known to contain no terminal token. All generating modes reproduced all 64 IDs in both spans at both capacities. The forced mode reads recorded inputs, runs the network and discards its outputs. It measures the cost remaining when almost all control and policy work is removed. It cannot transcribe.

## GPU kernels

Nsight Systems node trace, 439-token prompt. Times sum over all six decoder layers per token. Percentages use the 1.861 ms of CUDA graph kernel execution as denominator. Fused work is assigned to the dominant operation. The smaller prompt measured 1.856 ms.

| Operation | µs/token | Graph share | Inductor kernel suffixes |
| --- | ---: | ---: | --- |
| Feed-forward expansion and contraction | 626 | 33.6% | 16, 17, 21 |
| Self-attention scores, softmax and value reduction | 452 | 24.3% | 3–6 |
| Self-attention QKV projection | 243 | 13.1% | 1 |
| Cross-attention scores, softmax and value reduction | 199 | 10.7% | 10–13 |
| Both attention output projections | 166 | 8.9% | 7, 14, 20 |
| Cross-attention query | 85 | 4.6% | 9 |
| Vocabulary projection | 60 | 3.2% | 22 |
| Remaining fusions, cache write and graph argmax | 30 | 1.6% | 0, 2, 8, 15, 18, 19, 23 |

The leading individual kernels were `triton_per_fused_mm_16` (314 µs), `triton_red_fused_mm_17` (259 µs), `triton_per_fused_mm_1` (243 µs), `triton_red_fused_bmm_5` (215 µs) and `triton_per_fused_bmm_3` (213 µs). The sixth contraction is fused into suffix 21. The mapping uses the generated Inductor calls and tensor extents for this build. Recheck it after compiler changes. The trace establishes elapsed time only. It does not establish memory bandwidth saturation or occupancy.

## Host overhead and synchronization

The detailed trace measured 111 kernels inside one CUDA graph launch and 40 outside per step. The latter used just 54 µs of GPU execution. A graph-level trace counted 14 copies per step, including seven tiny device-to-host copies and one 4,608,000-byte device copy matching the encoder output size. That large copy took about 26 µs.

| Long prompt trace | Wall per step | GPU activity | No recorded GPU activity |
| --- | ---: | ---: | ---: |
| Graph level | 3.988 ms | 1.979 ms | 2.009 ms |
| Individual nodes | 4.543 ms | 1.954 ms | 2.589 ms |

The graph-level figure counts the whole graph interval as GPU activity. The node figure takes the union of kernel and transfer intervals. Both traces slow the loop relative to 3.227 ms unprofiled. The gaps include instrumentation, CPU dispatch, scheduling and synchronization. They cannot all be reclaimed.

There were 11 stream synchronizations per step. One after decoder dispatch during the NaN check took 1.802 ms, two inside token adjustment took 0.067 ms combined, six inside masked updates took 0.210 ms and two after updates took 0.060 ms. Of the 2.139 ms total, **1.759 ms overlapped GPU work**. Adding waits to kernel time would double-count the same work. The unprofiled forced control is a better guide to the size of the opportunity. Its 1.933 ms leaves a 1.294 ms difference from stock, including policy execution as well as host work.

## Optimization order

1. Prototype fixed-shape token selection and writes with a device-side stop flag. Preserve error reporting, prompt protection, EOS and timestamp boundary removal. Measure how often to poll and how much extra work occurs at termination. Check full sequences including silence and repeated tokens.
2. Keep capacity for 4,096 tokens but restrict attention reads to valid positions or a small set of length buckets. Generated self-attention computes 12 × 4,096 scores on each step, even at short prefixes. The 1,024-slot control saved about 0.31 ms in the longer forced replay. A permanent context reduction would lose support for long sequences.
3. Profile the remaining projection kernels before writing custom GEMV code. Measure achieved bandwidth and evaluate fused or reduced-precision variants with identical token traces and free generation. A dedicated softmax rewrite has a smaller potential benefit here.

The combined 2.179 ms result is near the Experiment 1 target of 2.2 ms per step for 10× offline throughput. The next test must include termination, longer prompts and complete files. These timings do not measure live note latency.

## Reproduce

Use the Experiment 1 WSL environment and regenerate its compiled fixtures first. This run used PyTorch 2.5.0+cu124, BF16 autocast, batch one, Nsight Systems 2025.6.3 and driver 582.05. Trace 64 consecutive steps beginning at decode call 33 for long-1 and 9 for short-0, after a whole-window warm-up. Capture begins inside the decoder hook and ends at the same point of the next iteration after 64 steps, including next-position preparation and a final drain. Each traced invocation and every full timing run checks the returned raw sequence against Experiment 1.

~~~bash
source ~/aria-bench1/bin/activate
bash benchmarks/capture4.sh node
bash benchmarks/capture4.sh graph
bash benchmarks/capture4.sh node short-0
for fixture in long-1 short-0; do
  python benchmarks/profile4.py --fixture "$fixture"
  python benchmarks/replay4.py --fixture "$fixture"
  python benchmarks/replay4.py --fixture "$fixture" --capacity 1024
done
python benchmarks/analyze4.py
~~~

Full traces and SQLite exports stay in build/experiment4. See the [long replay](results4/long-1.json), [short replay](results4/short-0.json), [long kernel ranking](results4/long-1-node.json), [short kernel ranking](results4/short-0-node.json) and [graph-level trace summary](results4/long-1-graph.json).
