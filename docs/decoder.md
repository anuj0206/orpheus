# Native decoding from saved features

[Results and review questions](../benchmarks/native/m4.md) · [Internal C++ API](../src/inference/decoder.hpp) · [Reference and benchmark driver](../benchmarks/native/decoder.cpp)

Build the [native tools](development.md) and [prepare weights](model-format.md). The decoder consumes one saved window at a time. Python, the source checkpoint and the upstream code are only required to produce reference data or score predictions. Native decoding starts after the audio encoder. It does not perform file stitching, silence correction or MIDI export.

## Run a window

`orpheus-decoder --generate` accepts one or more Safetensors files. Each needs a contiguous FP32 `encoder` of shape [1500,768] and an FP32 vector `prompt` of integral token IDs. The fixture format uses exact small integers in FP32 because the native Safetensors reader has no integer type wider than I8. Use [0] for a fresh context. A continuation starts with optional held keys or pedal followed by BOS and complete event history.

~~~powershell
$decoder = ".\build\native\release\orpheus-decoder.exe"
& $decoder --generate build/piano-int8.safetensors build/m4/int8-short-0.safetensors
~~~

Each JSON line contains the input stem, precision, number of choices, stopping reason, generated IDs after trimming and `complete`, the count of leading IDs in usable complete events. Only consume `tokens[:complete]`. The remaining IDs can include EOS, a partial event or a suspected repetition. Treat budget, context and repetition stops as incomplete windows. Bulk generation processes subsequent windows and exits 3 if any window was incomplete. Nonfinite logits produce an error and exit 1.

## CUDA Graph replay

The default decoder uses C2 with Full preparation. It prepares all six capacities (128 through 4,096 positions) during construction. No explicit warmup is needed. The optional Automatic policy prepares through 1,024 and builds larger graphs on demand. Repeated warmup calls between requests prepare only missing graphs.

~~~cpp
using namespace orpheus::inference;
Decoder full(model);       // C2, all six prepared at construction
Decoder automatic(model, {.preparation = GraphPreparation::automatic});
automatic.warmup();        // optional
Decoder single(model, {.layout = GraphLayout::single}); // C1
Decoder lazy(model, {.preparation = GraphPreparation::lazy});
Decoder eager(model, {.preparation = GraphPreparation::disabled});
~~~

These are alternative configurations. Each decoder has its own workspace and graph executables. All buckets within one decoder share the weights, buffers and KV allocation. Captured addresses must remain valid until the stream drains. Capture or launch failures surface as errors. Use Disabled for the explicit eager control.

Prefill and forced diagnostic steps use eager kernels. By default, free steps replay one graph per token (A), including the GPU selection and stopping policy. Optional trace copies run outside capture. Each result counts launches per capacity in `replays`, including queued work past a stop. During a polling group the host selects a bucket using the prompt length plus the scheduled choice index. Stopped device state prevents later queued steps from updating KV or publishing choices.

Two experimental Full configurations compare four-step launches with A. The [replay benchmark](../benchmarks/native/m5-replay.md) covers their costs and stop behavior.

~~~cpp
Decoder unrolled(model, {.replay = GraphReplay::unrolled}); // B
Decoder bounded(model, {.replay = GraphReplay::bounded});   // C
~~~

Both retain single-step graphs alongside their grouped graphs. A group needs four slots in the current poll interval, budget and attention bucket. The scheduler uses single steps for tails, bucket crossings and logit traces. Polls of 1 or 2 always use single steps. `grouped_launches` counts the four-slot subset of `replays`. In C the GPU may terminate the group early, so `scheduled` counts reserved slots and `steps` counts actual choices. The host checks for cancellation after each poll.

The native `--generate`, `--verify` and `--strict` commands use the C2 default. The original `--bench`, `--bench-bulk`, `--profile`, `--compare` and `--diagnose` commands preserve their eager baselines. For interleaved eager, C1 and C2 runs, use [the graph benchmark](../benchmarks/native/m5-graphs.md).

## Single-token attention

With Full C2 and single-step replay, the RTX 4050 Laptop GPU (SM 8.9) uses [ordered attention](../benchmarks/native/m54-numerics.md) for single-token cross-attention and self-attention buckets from 256 through 4,096. The 128 bucket, other GPUs and other graph modes default to the reference. The decoder resolves this once before allocating its arena. The ordered plan adds 192 KiB plus two alignment bytes. Forced diagnostic steps follow the same plan as graph replays in that decoder.

The offline window and file APIs independently select [ordered tiling](../benchmarks/native/m81.md) for the encoder and multi-row prompt cross-attention on this GPU. Causal prefill and live preview keep their previous defaults.

Omit `DecoderOptions::attention` for automatic selection. Pass `AttentionPlan{}` or `--attention ref` to force the original reference. Override cross-attention alone with `--attention ordered`, or specify cross and all six self-attention buckets with `--attention ordered,ref,ordered,ordered,ordered,ordered,ordered`. The C1 control uses the final self-attention entry. The [M5.3 split plan](../benchmarks/native/m53-attention.md) below remains experimental and can change musical events.

~~~cpp
AttentionPlan plan;
plan.cross = {256, 8};
plan.self.fill({256, 8});
plan.self[0] = {256, 1};
plan.self[1] = {256, 4};
Decoder trial(model, {.attention = plan});
~~~

For the same experiment on a saved window, use the plan before the CLI action.

~~~powershell
& $decoder --attention "256x8,256x1,256x4,256x8,256x8,256x8,256x8" --generate build/piano-int8.safetensors build/m4/int8-long-1.safetensors
~~~

## Polling by workload

The CPU queues a fixed number of token choices, then reads GPU status and checks for cancellation. The first group includes the choice made during prefill. The GPU checks for a stop after every choice. A larger interval reduces CPU waits but can delay cancellation and leave more work queued after a stop. The interval stays fixed for one request. `generate` still returns one result at the end of the window.

| Workload | Choices per check | Default use |
| --- | ---: | --- |
| `diagnostic` | 1 | Plain C++ request |
| `interactive` | 4 | `Request::live`, `Request::bulk` and `--generate` |
| `delayed` | 8 | Opt in for delayed transcription |
| `offline` | 16 | Opt in for offline processing |

Select a preset per request or set `poll` directly to 1, 2, 4, 8, 16 or 32. The CLI accepts the same names or counts after the model path and applies the interval to all supplied windows.

~~~cpp
auto request = Request::bulk(encoder, prompt, Workload::delayed);
auto result = decoder.generate(request);
~~~

~~~powershell
& $decoder --generate build/piano-int8.safetensors --poll offline build/m4/int8-short-0.safetensors
~~~

## Live window previews

For offline use, `Request::bulk(encoder, prompt, Workload::offline)` returns a single result through `generate`. The CLI also stays final-only for every polling interval. Use `Request::live` in C++ to see provisional events during the same synchronous call.

~~~cpp
std::vector<WindowEvent> preview;
auto request = Request::live(encoder, prompt, [&](std::span<const WindowEvent> snapshot) {
    preview.assign(snapshot.begin(), snapshot.end());
});
auto result = decoder.generate(request);
~~~

Each changed snapshot replaces the previous preview for this window. Start with an empty preview. A poll that completes several events publishes them together. A poll with only a partial event or EOS sends no duplicate. A repetition stop can shorten the preview or clear it entirely. Check the returned `result.stop` for completion, cancellation or failure.

Events use window-relative milliseconds. A note onset waits for pitch, timestamp and velocity. A sustained note ending carries pitch and timestamp. Pedal up and down carry a timestamp. Prompt history stays out of the preview. Cross-window revisions and final commitment belong to the future session layer.

The callback runs on the decoding thread after the poll synchronizes. Its span expires on return. Copy any events needed later, keep the callback short and leave the request and decoder inputs unchanged. A stop request from the callback prevents submission of the next group. Reentering the same decoder through `generate` or `warmup` throws. A callback exception propagates to the caller and the decoder can be reused.

Live requests copy just the scheduled token slots for each group alongside the status read. The host parses up to the valid length, excluding any suspect suffix. Offline requests skip these transfers and download tokens once at the end. The `preview_int8` and `preview_bf16` tests compare live and offline results, including the usable token prefix, and exercise retractions, cancellation and error recovery.

## Repetition guard

`Request::bulk` and `--generate` enable the GPU guard even when the polling preset is `diagnostic`. The plain C++ request keeps the guard off for reference comparisons. The verification suite exercises both paths.

The guard examines only the current continuation. It flags eight pedal openers in a row with no timestamps, or sixteen consecutive pedal/timestamp pairs spanning at most 250 ticks (2.5 seconds). An intervening note event breaks the run. These are provisional thresholds. The 24 labeled native runs had at most two consecutive pedal events between notes, while both 64-choice silence probes contained 32. Unusual real pedal activity can still trigger the guard.

On detection, the device sets `Stop::repetition` and prevents further sequence and KV writes. The raw IDs remain available for diagnosis. The usable prefix ends before the suspect run. Callers must preserve unresolved notes and pedal state for recovery. Audio-based silence detection belongs to the future session and frontend.

## Execution contract

- `Decoder` owns one single-caller workspace and shares an immutable model. Keep the same CUDA device current. `generate` borrows host inputs until it returns and produces owned output.
- Every window rewrites cross KV for all six blocks and processes the entire prompt. Valid self KV length starts over, so stale storage is inaccessible. The last prefill row yields choice zero. Each further step appends the previous choice to the self cache, attends to its valid prefix and reuses the window's cross KV.
- The GPU stores the sequence, position, logical length, choice count and stop reason. The position is also the valid self KV count before the next step. Queued steps after a stop can run scratch computations. They skip token and KV writes. The host observes cancellation between groups. The library drains its stream before returning.
- A 72 MiB self cache and 26.37 MiB cross cache persist across calls. One arena holds FP32 residual and normalized rows, BF16 intermediates, logits, reusable INT8 unpack space and a dedicated cuBLAS workspace. Encoder staging shares temporary storage with decoder activations. The measured explicit workspace is 166.90 MiB including caches and control buffers. CUDA context, graph executables, library internals and host diagnostics are excluded.
- [Selection](../src/cuda/kernels/select.cu) rejects nonfinite logits. It rounds the 1.05 multiplier on pedal-off ID 389 back to BF16, breaks argmax ties by smaller ID, and rounds the probability-weighted local ID half up by default. The local set includes the winner and IDs at least 392 within two bins. This last adjustment can change the token even when the top two scores agree across implementations.
- EOS (1) is retained. A timestamp at or beyond 20 seconds (ID 2418) ends generation and removes the opener preceding it without trimming the prompt. The 4096-slot cache supports index 4095. As in upstream batch-one inference, generation reserves the final sequence slot for padding. It returns a context stop at length 4095. It never returns padding as music.

### Token selection

`DecoderOptions::selection` defaults to `SelectionMath::aria` for both precisions, including eager execution and captured graphs. It mirrors the [warmed Aria selector](../benchmarks/native/m56-numerics.md) on the checked inputs. Use `SelectionMath::fused` for the earlier reduction and nearest-even rounding. The decoder CLI accepts `--aria-selection` or `--fused-selection` before any attention override and action. The selector is fixed when the decoder is constructed.

## Reproduce reference checks

Use the WSL environment and the compiled fixtures from [Experiment 1](../benchmarks/experiment1.md) plus the `gemv.so` build command from [Experiment 6](../benchmarks/experiment6.md). Run from the repository root. The script uses the pinned upstream model and its prefill, single-token math attention and token adjustment. It reuses identical FP32 embeddings and prompts for each precision. No native outputs feed the reference.

~~~bash
source ~/aria-bench1/bin/activate
python tests/reference/decoder.py
# Optional control changing only the upstream prefill attention backend
python tests/reference/decoder.py --math-prefill --out build/m4math
~~~

In the Windows developer shell, configure both models or only the mode being tested.

~~~powershell
cmake --preset release "-DORPHEUS_INT8_MODEL:FILEPATH=$PWD/build/piano-int8.safetensors" `
  "-DORPHEUS_BF16_MODEL:FILEPATH=$PWD/build/piano-bf16.safetensors" `
  "-DORPHEUS_DECODER_FIXTURES:PATH=$PWD/build/m4"
cmake --build --preset release
ctest --preset release
$decoder = ".\build\native\release\orpheus-decoder.exe"
& $decoder --verify build/piano-int8.safetensors build/m4
& $decoder --strict build/piano-int8.safetensors build/m4
& $decoder --bench build/piano-int8.safetensors build/m4
~~~

The default `policy` test checks the presets without a model. The optional CTest runs use `--verify`. Clear `ORPHEUS_DECODER_FIXTURES` to disable them. The driver checks every upstream choice on identical logits using the independent CPU policy and the GPU. It then forces each reference prefix, compares six prefill block outputs and all raw next logits, and runs generation under all six polling intervals. The raw silence probe has a 64-choice budget. The guarded probe stops after 32 choices. Tests check reset after a poisoned encoder or repetition, invalid prompts and intervals, cancellation before submission, partial events and scheduled steps beyond a stop.

These are numerical **regression bounds** for the M4 fixtures. They were set after observing the initial comparison and do not establish musical equivalence. Every element must be finite and both limits apply.

| Comparison | Maximum absolute error | RMSE |
| --- | ---: | ---: |
| First prefill block | 0.025 | 0.0015 |
| Each prefill block | 0.25 | 0.012 |
| First raw logits | 0.30 | 0.03 |
| All forced raw logits | 0.75 | 0.025 |

Verification requires consistent stop reasons and selection counts, exact short generation, the same number of occurrences of each attack pitch, release pitch and pedal direction, and identical outputs across polling intervals. For music it flags more than two forced-choice differences per fixture, timing shifts over 50 ms or velocity shifts over five. Each mismatch includes the first divergent zero-based step, competing IDs, biased logits, top-two margins and event changes. Match events by type, pitch or pedal direction and occurrence index. The report preserves reordering separately.

**Use `--strict` to check exact parity.** It additionally exits 2 on any remaining token divergence. Exit 1 denotes a failed check or execution error. The default numerical checks can pass while the strict gate fails. Do not approve release from the regression checks alone.

## Check against aligned MIDI

The commands below preserve the historical fused M4 baseline consumed by the [M5.6 comparison](../benchmarks/native/m56-numerics.md#reproduce). Use that comparison to evaluate the current default against the saved baseline.

Use the existing Experiment 3 WAV and MIDI files and `build/experiment6/runs.json`. The encoder is upstream PyTorch in both modes. Only the decoder is native. The script checks source hashes and uses the Experiment 6 scoring rules with an independent assignment cross-check. The scoring region is seconds 10 through 20. Release and pedal-extended ending scores use the same predicted off events against different labels.

~~~bash
python tests/reference/decoder_validation.py encode
~~~

~~~powershell
$windows = (Get-ChildItem build/m4-validation/*.safetensors).FullName
foreach ($mode in "int8", "bf16") {
  & .\build\native\release\orpheus-decoder.exe --fused-selection --generate "build/piano-$mode.safetensors" $windows |
    Set-Content -Encoding ascii "build/m4-validation/$mode.jsonl"
}
~~~

~~~bash
python tests/reference/decoder_validation.py score
~~~

Keep large fixtures and raw musical sequences under `build/`. The comparison writes per-recording scores to `build/m4-validation/scores.csv`.

## Diagnose individual validation failures

After generating and scoring the validation windows, run the targeted reference capture in WSL.

~~~bash
python tests/reference/decoder.py --validation --out build/m4-probes
~~~

Run the Windows comparison on the resulting traces. `--compare` checks policy and forced replay, then reports unconstrained differences for each supplied trace. It allows new event counts. Exit 2 indicates token differences. The numerical regression bounds above are specific to the three fixed fixtures.

~~~powershell
foreach ($mode in "int8", "bf16") {
  $files = (Get-ChildItem "build/m4-probes/$mode-*.safetensors").FullName
  & .\build\native\release\orpheus-decoder.exe --fused-selection --compare "build/piano-$mode.safetensors" $files |
    Set-Content -Encoding ascii "build/m4-validation/$mode-probes.jsonl"
  if ($LASTEXITCODE -eq 1) { throw "Comparison failed" }
}
~~~

Finally, run `python tests/reference/decoder_validation.py probes` in WSL. It joins the eager, compiled and native counts, checks replay against the bulk output, and removes raw token sequences from the saved report.

## M5.0 diagnostic replay

See [the investigation and commands](../benchmarks/native/m5-parity.md). An optional forced prefix ends at the requested ID count, even in the middle of a polling group. A full-length prefix still forces the entire trace. These diagnostics copy logits to the host and must stay outside timed runs.

## M5.1 native profiling

Use a CUDA developer shell with Nsight Systems and Compute on PATH, the prepared models and the M4 short and long fixtures. Build a separate Release executable. The opt-in flag only adds capture markers to the benchmark executable. For a split toolkit, point `ORPHEUS_PROFILER_INCLUDE` and `ORPHEUS_NVTX_INCLUDE` at the directories containing `cuda_profiler_api.h` and `nvtx3/nvToolsExt.h` respectively.

~~~powershell
cmake --preset release -B build/m5/native -DORPHEUS_PROFILE_DECODER=ON
cmake --build build/m5/native --target orpheus-decoder
$exe = (Resolve-Path build/m5/native/orpheus-decoder.exe).Path
$out = "build/m5"
~~~

### Baseline

Run without any profiler attached. `--bench-bulk` enables the repetition guard. The original `--bench` remains unguarded. Each process runs both fixtures with rotating intervals 1, 4 and 8, one reference pass, a warmup per interval and five samples per interval. Keep other GPU work and builds separate. To match the recorded ordering, collect run 1 before the traces and runs 2 and 3 after the Systems captures and Compute decode sample.

~~~powershell
foreach ($run in 1,2,3) {
    $suffix = if ($run -eq 1) { "" } else { "-$run" }
    $modes = if ($run -eq 2) { "bf16","int8" } else { "int8","bf16" }
    foreach ($mode in $modes) {
        & $exe --bench-bulk "build/piano-$mode.safetensors" build/m4 |
            Set-Content "$out/$mode-bench$suffix.jsonl" -Encoding ascii
        if ($LASTEXITCODE) { throw "Failed $mode run $run" }
    }
}
~~~

### Timeline

Capture exactly one warmed bulk request per process, with model loading, two prior requests and the output comparison outside the measured range. No score copies or per-layer instrumentation. The application checks that tokens, completion and stopping match the warmup.

~~~powershell
foreach ($case in "int8-short-0-p4","int8-long-1-p4","bf16-long-1-p4","bf16-short-0-p4","int8-long-1-p1","int8-long-1-p8") {
    $fixture, $poll = $case -split "-p"
    $mode = $fixture.Split("-")[0]
    nsys.exe profile -f true -o "$out/$case" --trace=cuda,nvtx --sample=none --cpuctxsw=none `
        --capture-range=cudaProfilerApi --capture-range-end=stop `
        $exe --profile "build/piano-$mode.safetensors" "build/m4/$fixture.safetensors" $poll
    if ($LASTEXITCODE) { throw "Failed capture $case" }
    nsys.exe export --type=sqlite --force-overwrite=true -o "$out/$case.sqlite" "$out/$case.nsys-rep"
    if ($LASTEXITCODE) { throw "Failed export $case" }
}
~~~

### Hardware counters

The INT8 long trace has 19 audio launches followed by 137 prefill launches, then 107 launches per scheduled step. Sample the first block including the embedding during prefill and at zero-based choice 249 (`156 + 248 * 107 = 26692`). These offsets depend on the kernel layout and cuBLAS implementation. Verify them before using a new build. Nsight Compute requires access to performance counters.

~~~powershell
$metrics = "gpu__time_duration.sum,sm__throughput.avg.pct_of_peak_sustained_elapsed,dram__throughput.avg.pct_of_peak_sustained_elapsed,sm__warps_active.avg.pct_of_peak_sustained_active,lts__t_sector_hit_rate.pct,smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct,launch__waves_per_multiprocessor"
foreach ($phase in "decode","prefill") {
    $skip, $count = if ($phase -eq "decode") { 26692,18 } else { 19,23 }
    ncu.exe --profile-from-start off --clock-control none --cache-control none `
        --launch-skip $skip --launch-count $count --metrics $metrics --csv --page raw `
        --log-file "$out/$phase-ncu.csv" $exe --profile build/piano-int8.safetensors build/m4/int8-long-1.safetensors 4
    if ($LASTEXITCODE) { throw "Failed counters for $phase" }
}
python benchmarks/native/analyze_decoder.py build/m5
~~~

The standard-library analyzer uses the Windows Nsight Systems 2026.3 SQLite schema and Nsight Compute raw CSV units. Run with assertions enabled. The analyzer checks launch order, activity accounting, expected polling copies and attention shapes. It assigns roles by the known eager schedule. Update that mapping before using fused kernels or graph traces. Keep full traces under `build`. Compare the three compact files with the [M5.1 report](../benchmarks/native/m5.md).
