# M5.5 · Reviewing single-token INT8 projections

**The down projection has lower occupancy and a small timing penalty.** On the long fixture it took 14.85 µs per call versus 14.33 µs for the same weight count in the up projection. Matching the up projection's time would save about 1.6 ms per long window. Together the three INT8 projections consumed 120.30 ms of useful GPU kernel time. No kernel, dispatch or model changes were made.

[Kernel](../../src/cuda/kernels/projection.cu#L20) · [Decoder calls](../../src/inference/decoder.cpp#L187) · [Trace reducer](inspect_gemv.py) · [Measurements](m55-gemv.jsonl)

## What one token costs

Each of the six layers runs three matrix-vector products (GEMVs) with INT8 weights. QKV creates the query, key and value vectors together. The feed-forward network expands the 768 features to 3,072, applies GELU and compresses the result to 768. The single-row path includes a one-token prompt. Multi-row prefill unpacks weights to BF16 and uses cuBLAS.

| Role | Input → output | Input type | Groups per row | Blocks | Weights + scales |
| --- | --- | --- | ---: | ---: | ---: |
| Self QKV | 768 → 2,304 | FP32 | 6 | 576 | 1,824,768 B |
| MLP up | 768 → 3,072 | FP32 | 6 | 768 | 2,433,024 B |
| MLP down | 3,072 → 768 | BF16 | 24 | 192 | 2,433,024 B |

- Each 128-thread block contains four warps. Each warp computes one output row. Every group of 128 consecutive signed bytes shares one FP32 scale.
- Lane `i` processes offsets `i`, `i+32`, `i+64` and `i+96`. At each offset the warp reads adjacent weights and matching input features. Each lane multiplies in FP32, forms a four-product subtotal, applies its group's scale and accumulates groups in order. Five shuffle additions combine the 32 partial sums. Lane zero rounds once to BF16.
- The input vector is shared across rows and occupies 3 KiB for QKV and up, 6 KiB for down. Each weight is needed once per call. The 18 matrices and scales total 40,144,896 bytes per step (38.29 MiB). These alone exceed the measured 24 MiB L2 capacity. The kernel uses 40 registers per thread, no explicit shared memory and no full dequantized weight buffer.

## Fresh C2 measurements

Nsight Systems, RTX 4050 Laptop GPU, Windows Release, INT8, M5.4 ordered attention, full C2, one step per replay, poll four. Each process generated the same window four times. Discard graph setup and the first window. For each of the remaining three, validate every graph node against the decoder schedule. Exclude prefill and queued steps past the stop. The reducer counts 84 useful replays per short window and 498 per long one, or 31,428 GEMV calls overall.

| Role | Short µs/call | Short ms/window | Long µs/call | Long ms/window |
| --- | ---: | ---: | ---: | ---: |
| QKV | 11.83 | 5.96 | 11.08 | 33.11 |
| MLP up | 15.27 | 7.70 | 14.33 | 42.81 |
| MLP down | 15.81 | 7.97 | 14.85 | 44.38 |

These are medians of three per-window means or totals. GEMV accounted for 32.2% of useful post-prefill kernel time on short and 28.6% on long. The short runs sped up over the capture. Down was 3.5–3.7% slower than up across all six paired windows. Use unprofiled interleaved trials for any future speedup claim. Node tracing can change wall time.

## What limits the kernel

The same number of weights goes through both MLP calls. Down has a quarter as many warps and four times the serial groups per warp. On this 20-SM GPU, up launches 3.2 waves of blocks, down only 0.8. The smaller grid and longer chains leave fewer independent warps to cover memory delays. This is consistent with the counters. The two calls also use different input types, so these timings cannot isolate a single cause.

| Nsight Compute, three-layer sample | Occupancy | Long scoreboard stalls | DRAM throughput | DRAM read bytes |
| --- | ---: | ---: | ---: | ---: |
| QKV | 81.4% | 7.6% | 80.7% | 1,834,624 |
| MLP up | 84.2% | 7.3% | 83.9% | 2,442,880 |
| MLP down | 55.0% | 17.9% | 77.2% | 2,445,056 |

These are medians across the first three layers at choice 249. The reads are within 1% of the weights and scales, consistent with effective input reuse. A separate six-layer capture verified nine global load requests per warp per group (four weights, four inputs and one scale). The observed 32-byte sector counts match contiguous accesses in all 18 launches. This checks coalescing at the load unit. Cache hits can keep these requests from reaching DRAM.

**Clock sensitivity.** With clocks and caches left unmanaged, the first QKV sample in the three-layer capture ran at 570 MHz and the other eight launches at roughly 2,040 MHz. The six-layer counter pass ran at 420–1,137 MHz and reported lower DRAM throughput (median 48–50%). Both passes and the [earlier profile](m5.md#hardware-counters) show the same occupancy and stall ranking. The exact bandwidth percentages vary with clock state and profiler replay. The data support testing memory access efficiency alongside parallelism. They do not establish a fixed bandwidth ceiling.

## Deferred optimization ideas

The profiling pass is complete. Keep the current implementation for M5. Revisit these questions using the full audio pipeline to measure the effect on transcription latency.

1. Can we issue the next group's loads earlier while preserving the exact order of the FP32 sums? This could benefit all three shapes. Check register use and occupancy.
2. Is dividing the long down-projection rows across more warps worth the extra reduction? Changing the reduction order risks the [same rounding problem seen in attention](m54-numerics.md). Equalizing up and down is a useful comparison. Other optimizations could save more.
3. Does staging the input in shared memory save enough work to justify the synchronization? The existing DRAM traffic and sector counts make this a lower priority. A straightforward four-byte load per lane also changes which products each lane sums unless the weight layout or lane mapping changes.

## Reproduction

Use the [developer shell](../../docs/development.md), [M5.1 profiler tools](../../docs/decoder.md#m51-native-profiling) and M4 saved features. The standard Release executable uses the measured device default. Use a fresh output directory for each run. For the Compute samples, skip 18 × (one priming step + six graph warmups + 248 decode steps) matching GEMV launches. Choice zero uses a multi-row prefill on this long fixture. The reducer requires Python 3.10+ with assertions enabled.

~~~powershell
$ErrorActionPreference = 'Stop'
$env:Path = "$(Resolve-Path build/cu134/bin/x64);$(Resolve-Path build/m5/nsight_systems/target-windows-x64);$(Resolve-Path build/m5/nsight_compute/target/windows-desktop-win7-x64);$env:Path"
$out = 'build/m55'
New-Item -ItemType Directory -Path $out -Force | Out-Null
$decoder = 'build/native/release/orpheus-decoder.exe'
$model = 'build/piano-int8.safetensors'
$short = "build/m4/int8-short-0.safetensors"
$long = "build/m4/int8-long-1.safetensors"
& $decoder --generate $model --poll 4 $short $long | Set-Content -Encoding ascii "$out/check.jsonl"
foreach ($case in 'long-1','short-0') {
  $f = "build/m4/int8-$case.safetensors"
  $p = "$out/$case"
  & nsys.exe profile --trace=cuda --cuda-graph-trace=node --sample=none --cpuctxsw=none -o $p $decoder --generate $model --poll 4 $f $f $f $f | Set-Content -Encoding ascii "$p.log"
  if ($LASTEXITCODE){throw "capture failed $case"}
  & nsys.exe export --type=sqlite -o "$p.sqlite" "$p.nsys-rep" | Set-Content -Encoding ascii "$p.export"
  if ($LASTEXITCODE){throw "export failed $case"}
  Get-ChildItem "$p.sqlite" | Format-List Name,Length
}
$metrics="gpu__time_duration.sum,sm__cycles_elapsed.avg.per_second,dram__cycles_elapsed.avg.per_second,dram__bytes_read.sum,sm__throughput.avg.pct_of_peak_sustained_elapsed,dram__throughput.avg.pct_of_peak_sustained_elapsed,sm__warps_active.avg.pct_of_peak_sustained_active,smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct,launch__waves_per_multiprocessor"
& ncu.exe --graph-profiling node --clock-control none --cache-control none --kernel-name regex:gemv_kernel --launch-skip 4590 --launch-count 9 --metrics $metrics --page raw --csv --log-file "$out/clock-check.csv" $decoder --generate $model --poll 4 build/m4/int8-long-1.safetensors | Set-Content -Encoding ascii "$out/clock-check.log"
if($LASTEXITCODE){Get-Content "$out/clock-check.csv" -Last 5; throw "counter profiling failed"}
Get-Content "$out/clock-check.csv" | Where-Object {$_ -match '^=='}
$metrics="l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum,l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum,lts__t_sectors_srcunit_tex_op_read.sum,gpu__time_duration.sum,sm__cycles_elapsed.avg.per_second,dram__cycles_elapsed.avg.per_second,dram__bytes_read.sum,sm__throughput.avg.pct_of_peak_sustained_elapsed,dram__throughput.avg.pct_of_peak_sustained_elapsed,sm__warps_active.avg.pct_of_peak_sustained_active,smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct,launch__waves_per_multiprocessor"
& ncu.exe --graph-profiling node --clock-control none --cache-control none --kernel-name regex:gemv_kernel --launch-skip 4590 --launch-count 18 --metrics $metrics --page raw --csv --log-file "$out/layers.csv" $decoder --generate $model --poll 4 build/m4/int8-long-1.safetensors | Set-Content -Encoding ascii "$out/layers.log"
if($LASTEXITCODE){Get-Content "$out/layers.csv" -Last 5; throw "counter profiling failed"}
Get-Content "$out/layers.csv" | Where-Object {$_ -match '^=='}
python benchmarks/native/inspect_gemv.py $out
~~~

The unprofiled short and long outputs matched the archived M5.3 reference JSON. Both Compute captures also reproduced the long output. The Systems traces check execution structure and counts. Raw reports and transcripts stay under `build`.
