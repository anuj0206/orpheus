# M5.2 · One graph versus six capacity buckets

**C2 is the default.** Replaying a captured step reduced median INT8 decoder wall time by 40.1% on the short window and 32.7% on the long one. The full-capacity C1 graph performed almost identically. The experiment establishes a benefit from replay on this machine. It gives little evidence of a separate speed advantage from bucketing with the current attention kernel.

[Measured summaries](m5-graphs.jsonl) · [Decoder configuration](../../docs/decoder.md#cuda-graph-replay) · [Eager profiling](m5.md) · [Benchmark source](graphs.cpp)

## Full windows

Median wall time in milliseconds, measured on Windows x64 Release with an RTX 4050 Laptop GPU, driver 582.05, CUDA compiler 13.4.92, MSVC 19.51 and the Balanced power plan. The engine revision is `2011365`. The paired timing harness accompanies this report. Inputs are the same saved encoder features and musical prompts used for M4. These times exclude model loading, graph preparation, audio encoding and capture.

| Precision | Window | Eager | C1 | C2 | C2 reduction vs eager | C2 faster than C1 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| INT8 | Short | 153.67 | 92.21 | 92.12 | 40.1% | 9/12 |
| INT8 | Long | 948.37 | 638.87 | 638.11 | 32.7% | 5/12 |
| BF16 | Short | 175.32 | 113.04 | 113.85 | 35.1% | 5/12 |
| BF16 | Long | 1,239.24 | 758.40 | 755.19 | 39.1% | 10/12 |

C2 beat eager in all 48 paired full-window trials. C1 and C2 medians were within 1% of one another in each row. On INT8 long, C2 had a slightly lower median but lost seven of the twelve paired trials. Keep C1 available and repeat after attention specialization.

- **Short.** One prompt token and 85 choices. Prefill produced the first choice. All 87 scheduled replays used capacity 128 with C2. Three were queued beyond EOS.
- **Long.** A 439-token prompt and 499 choices. C2 used 73 replays at capacity 512 and 426 at capacity 1,024. This includes one extra queued step at the window boundary. Both layouts polled 125 times. Median INT8 decode time per useful choice after prefill fell from 1.839 to 1.216 ms.
- **Work held constant.** The guard was enabled, the CPU checked status every four choices and the GPU checked stopping every choice. C1 and C2 ran the same kernels with the same physical KV strides. The attention capacity changes the valid view and dynamic shared memory reservation. Cross-attention always uses 1,500 positions. A replay submits one step. A multi-step graph or device loop remains a separate experiment.

## Fixed work

With the budget capped at 64 choices (prefill and 63 decode steps), the short and long C2 runs stayed in buckets 128 and 512 respectively. Median wall time in milliseconds follows.

| Precision | Prompt tokens | Eager | C1 | C2 |
| --- | ---: | ---: | ---: | ---: |
| INT8 | 1 | 128.17 | 67.22 | 67.31 |
| INT8 | 439 | 145.58 | 107.31 | 107.24 |
| BF16 | 1 | 133.66 | 82.23 | 82.57 |
| BF16 | 439 | 192.13 | 121.91 | 121.97 |

The harness ran an eager reference, one warmup per mode, then 12 interleaved rounds per workload, using all six execution orders twice. Each round checked tokens, steps, stop reason, last choice, complete prefix, poll schedule, graph capacities and constant prepared graph count outside timing. The summaries contain median and nearest-rank p95 across calls. With 12 rounds, p95 is the maximum. The per-step field summarizes each call's average post-prefill CUDA event time per useful step, including polling gaps and extra work. Individual token latency remains unmeasured.

## Preliminary preparation costs

Median milliseconds over ten constructions per configuration with a **resident model** and initialized CUDA context. Each policy had a warmup construction and the order rotated across trials. Ready time covers the entire decoder constructor, including workspace allocation and preparation. Preparation includes the dummy step, graph capture, instantiation, first replay and stream completion. The last column times an immediate optional `warmup()` after construction.

| Configuration | Graphs at return | INT8 ready | BF16 ready | Remaining INT8 / BF16 |
| --- | ---: | ---: | ---: | ---: |
| Disabled | 0 | 0.79 | 1.24 | — |
| C1 automatic | 1 | 7.19 | 7.66 | — |
| C2 automatic | 4 | 10.77 | 11.33 | 4.47 / 4.87 |
| C2 full | 6 | 12.71 | 13.87 | — |
| C2 lazy | 0 | 0.63 | 0.91 | 11.76 / 13.24 |

Preparing all six graphs added about 2 ms to the median INT8 constructor time over the initial four. After these measurements Full became the default to avoid first-use graph creation during streaming. The startup benchmark retains explicit policies for historical comparison. Deferred work measured by explicit warmup includes a separate priming pass. This does not measure a first-use stall during playback. Cold process startup, cumulative savings over eager, graph-specific memory costs, first-use delays during paced replay and cancellation latency remain open.

## Correctness

The graph tests checked active BF16 logits byte for byte against native eager under both weight modes. They exercised polling every 1, 4 and 8 steps on short, long and guarded silence windows. Synthetic prompt lengths covered both sides of every interior bucket boundary, the last usable context slot and an EOS just before a bucket switch. They also covered lazy capture, a full constructor, repeated warmup and reuse after a stop.

All 24 C2 validation outputs matched their archived native eager results across 18,371 choices. All six C2 reference reports matched the prior native reports. The two [upstream musical discrepancies](m5-parity.md) remain open.

The model-free runtime test injects a capture failure, reuses the stream and verifies that a replay observes changes to device inputs. Compute Sanitizer memcheck reported zero errors and zero leaked bytes on consecutive INT8 short and long C2 windows.

## Reproduce

Use [the native build](../../docs/development.md) with the prepared models and M4 fixtures. Run in a Windows CUDA developer shell. Keep profilers and other GPU work out of the timed runs.

~~~powershell
cmake --build --preset release
ctest --preset release -R "graphs_"
$out = "build/m5"
New-Item -ItemType Directory -Force $out | Out-Null
foreach ($mode in "int8","bf16") {
    $model = "build/piano-$mode.safetensors"
    & build/native/release/orpheus-graphs.exe --startup $model |
        Set-Content "$out/$mode-startup.jsonl" -Encoding ascii
    if ($LASTEXITCODE) { throw "Startup failed" }
    & build/native/release/orpheus-graphs.exe --bench $model build/m4 |
        Set-Content "$out/$mode-graphs.jsonl" -Encoding ascii
    if ($LASTEXITCODE) { throw "Benchmark failed" }
    & build/native/release/orpheus-decoder.exe --verify $model build/m4 |
        Set-Content "$out/$mode-verify.jsonl" -Encoding ascii
    if ($LASTEXITCODE) { throw "Reference check failed" }
}
python benchmarks/native/summarize_graphs.py $out | Set-Content "$out/summary-graphs.jsonl" -Encoding ascii
~~~

The standard-library Python summary reads device metadata from the corresponding verification reports. The native driver needs no Python runtime. Use [the validation commands](../../docs/decoder.md) to reproduce the separate 24-output comparison with the M4 validation fixtures.
