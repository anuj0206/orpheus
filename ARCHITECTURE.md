# Orpheus engine design

Orpheus is the native inference engine. Aria-AMT is the upstream transcription model. This document records design decisions after [Experiments 1–6](README.md). M4 connects the [native runtime](docs/development.md), [prepared model loader](docs/model-format.md) and [decoder operations](docs/decoder-ops.md) into a [six-block decoder](docs/decoder.md). See the [measurements, parity gaps and review questions](benchmarks/native/m4.md).

## First release

Ship a Windows x64 command-line program that turns a [WAV, FLAC or MP3 recording](docs/m7.md) into a piano MIDI file on one NVIDIA GPU. Start with piano-medium-double-1.0, batch one, and the RTX 4050 Laptop GPU. A musician should eventually be able to use a desktop app without installing Python, WSL or a development toolkit.

| Decision | Rationale | Revisit when |
| --- | --- | --- |
| Native Windows first, WSL for research | File playback and future audio capture run in the user's desktop environment. The six experiments already have a working WSL reference. | A Linux deployment or a second build runner justifies release testing there. |
| C++20 static library with CUDA, CMake, Ninja and CTest | Both the CLI and future desktop app can call the same code. Keep CUDA and Windows headers private. | A plugin, language binding or separate process needs a stable binary interface. |
| Explicit Aria operations and tensor shapes | One known checkpoint, one graph and a predictable memory budget. | A second model needs a different graph. |
| INT8 weight-only for 18 decoder projections, BF16 comparison mode | [Experiment 6](benchmarks/experiment6.md) saw 5.43 s versus 5.92 s on 45 seconds of music, both at 99.32% pooled onset F1. | Short-context quality or native profiling changes the tradeoff. |
| Synchronous single-window inference, asynchronous capture outside it | Tests can reproduce each call. The audio callback never waits for CUDA. | Traces show useful work that overlaps on additional streams. |

This is a product choice. A Linux-first server would prioritize deployment and batch throughput. A desktop piano tool needs device selection, reliable timestamps, suspend/resume and straightforward installation. [Windows CUDA](https://docs.nvidia.com/cuda/cuda-installation-guide-microsoft-windows/index.html) and [CUDA on WSL](https://docs.nvidia.com/cuda/wsl-user-guide/index.html) provide separate paths for those workflows. The Windows target still requires a supported NVIDIA GPU. CPU-only and other GPU backends remain outside v1.

## Boundaries and ownership

```text
WAV / FLAC / MP3 reader                replay clock / WASAPI later
      |                                            |
      +------------ mono float PCM at 16 kHz ------+
                             |
                   Transcription session
          sample clock, window selection, prompt,
           active notes, pedal, event revisions
                             |
           Window request -> Engine -> Window result
                              |
           immutable Model + exclusive Workspace
             frontend -> encoder -> decoder
                             |
                token selection and stopping

Session output -> committed events -> MIDI writer
               -> provisional events -> piano roll later
```

| Owner | State | Reset boundary |
| --- | --- | --- |
| Model | Checkpoint schema, packed weights, scales, device identity | Model unload |
| Workspace | Nonblocking stream, library handles, FFT plans, scratch, encoded audio, KV storage, token buffers and status | Reuse allocations across requests. Invalidate logical contents on new audio. |
| Session | Audio history, absolute sample positions, previous musical events, prompt, revisions, committed frontier | New recording, seek or explicit discontinuity |
| Adapter | Audio file decoding and conversion, microphone buffers, replay clock or MIDI serialization | Device or file lifetime |

One workspace handles one call at a time. A session must not store device pointers. The engine retains the model until outstanding device work completes. A future second stream gets its own workspace. Keep scheduling out of model code.

### Request and result contract

- The synchronous call borrows 480,000 mono float samples, a signed 64-bit sample origin, a valid sample range excluding padding, a prompt ending at the generation cursor, and a half-open output interval. Prompt IDs include BOS and may include previous events. Validate all sizes, IDs and interval bounds before submission.
- The result owns generated token IDs, the last complete event boundary, a stop reason and optional timings. Distinguish EOS, timestamp boundary, context exhaustion, budget exhaustion, cancellation and invalid numbers. Propagate CUDA failures separately. Never present overflow as a successful empty window.
- Translate each local 10 ms timestamp to an absolute sample using the window origin plus 160 samples per tick. Keep event time separate from host publication time. A sustained note may begin in one window and end in another. Repeated pitches need distinct identities.
- Offline mode follows upstream first-window and shifted-prompt rules. Commit each interval once and flush the final padded window. Preserve sustained note endings and pedal changes through quiet tails. Expose a warning for any truncated interval.

### M4 review Q3 · Silence and repetition

The session may skip inference only when no note is active, the pedal is up and no pending events need resolution. Keep the sample clock advancing through skipped audio. Use three safeguards at different stages.

1. **Exact silence.** Before running the frontend, bypass an idle window when all valid PCM samples are zero. Check the whole window so padding or a quiet tail cannot hide earlier music.
2. **Background noise.** Share the [M7 adaptive detector](docs/m7.md#q61-shared-adaptive-silence-detection) between file and live sessions. Estimate the noise floor from frame energy and peaks. Run inference when activity is uncertain. Keep a rolling buffer while idle and include audio from before wake-up so the first quiet attack survives. Tune the detector on room noise, soft notes and decays.
3. **Repetitive output.** The [M4 bulk decoder](docs/decoder.md#repetition-guard) flags pedal loops on the GPU and withholds the suspect suffix from the usable prefix. Keep raw reference generation available. The [offline session](docs/m7.md#q63-recover-incomplete-windows) retries an adjusted request or reports a gap.

Test each safeguard separately against [the silence and partial-window failures](benchmarks/experiment1.md). Measure work skipped and false stops. Check for missed soft attacks, lost note endings, stuck notes and dropped pedal changes, including genuine repeated pedaling. Choose thresholds from these tests.

## Compute decisions

**Use precision per operation.** INT8 covers combined self QKV and the two MLP matrices in each of six decoder blocks. Retain FP32 accumulation and BF16 outputs for the packed projection path. Begin with the tested warp kernel for a single token. Keep other operations at their validated reference precision. INT4 remains experimental.

**M3 review Q2 · INT8 prefill.** Unpack one matrix at a time into a reusable 4.50 MiB BF16 scratch region and call cuBLAS. Keep its 4 MiB library workspace separate. This avoids retaining 74.25 MiB of duplicate weights. If profiling identifies prefill projections as a bottleneck, benchmark a custom weight-only INT8 GEMM that dequantizes tiles during multiplication.

### Decision 1 · Tensor views

Use non-owning `TensorView<T, Extents...>` with compile-time rank, fixed extents where known and `std::dynamic_extent` for variable dimensions. Keep shape and strides in elements. A move-only RAII `DeviceBuffer` owns its allocation. Views can also borrow external memory. The owner must keep storage alive until all queued GPU work using it completes. Operations accept views and write to explicit destinations. Views never free storage.

Validate dynamic extents and the reachable address range when constructing a view. Slicing preserves strides. Reshape without a copy only when the layout permits it. For example, slicing a contiguous BF16 key cache from [12, 4096, 64] to [12, 512, 64] preserves the head stride of 262,144 elements. Attention must honor that stride and the logical length. Represent grouped INT8 weights and their FP32 scales together.

### Decision 2 · GPU memory management

Allocate dedicated device buffers for weights and scales at model load. Give each inference workspace its own persistent buffers for self KV, cross KV, tokens and other state that must survive between steps. Reuse these allocations across windows while resetting their logical contents as required. Keep steady-state inference free of GPU allocations and deallocations.

Preallocate one scratch arena per workspace for temporary tensors and library work areas. At initialization, lay out aligned, bounds-checked regions and expose them through typed views. Size the arena for peak simultaneous use. Sequential stages can share a region once all prior GPU reads and writes to it are ordered before reuse. Use stream dependencies when work spans streams. Keep any output needed by the next stage live until its last consumer finishes.

**Bound memory.** At batch one the selected INT8 weights and scales occupy 38.29 MiB. BF16 self KV at 4,096 positions occupies 72 MiB. Cross KV at 1,500 positions occupies 26.37 MiB. These are partial costs. Track all other weights, buffers, temporary storage, library workspaces and peak device memory.

**Separate capacity from work.** Reserve the full 4,096-token decoder capacity. Use causal attention over the valid prefix, with explicit masking when rounding up to a bucket. Cache per-layer cross KV for the current encoder output. A new audio window invalidates cross KV and all dependent decoder state. Re-prefill musical prompts. Bidirectional attention and window normalization make naive reuse unsafe.

### Decision 3 · Explicit execution with optional CUDA Graph replay

Write one explicit C++ implementation and keep eager execution available for validation and profiling. Start with one compute stream. Capture the single-token decoder step first, after validating eager generation. Keep the frontend, encoder and prefill eager initially. Both replay strategies read the current token, position, valid length and stop state from stable device storage.

**M5.2 Q2 · Graph layout.** Build both configurations on the same replay path. Use C2 by default and keep C1 as an explicit benchmark control. The [first measurements](benchmarks/native/m5-graphs.md) use one token per launch to isolate layout costs.

- **C1, single graph.** Capture only the 4,096-position configuration. Let attention kernels bound work using the actual valid length.
- **C2, default.** Capture graphs with self-attention capacities of 128, 256, 512, 1,024, 2,048 and 4,096 positions. Share the full KV allocation. Choose the smallest bucket covering the valid length including the new key, and mask unused positions. Track scheduled positions on the host so a group of queued steps can switch graphs at a boundary without an extra status read. Device stop checks still apply to every step.

**Native decoder benchmark.** Compare eager, C1 and C2 with identical INT8 weights, token policy, cache layout and polling interval. First verify token IDs, stop reasons and cache bounds against eager, including a stop just before a bucket change. Test lengths immediately below, at and above each interior boundary and the final valid slot. Time warmed fixed-work replay and full generation separately on the Experiment 1 fixtures. Report median and p95 step latency, complete window time, capture and instantiation cost, and peak device memory. Include graph switches in timed runs. Repeat the comparison after attention specialization and review any change to the default with the project owner.

**M5.2 Q1 · Graph preparation.** When replay is enabled, prepare graphs during decoder construction once the model, kernel choices and workspace addresses are stable. Ordinary callers can generate immediately without a separate warmup call. Keep prepared graphs for the lifetime of that decoder and reuse them across audio windows.

| Preparation policy | At decoder construction | During generation |
| --- | --- | --- |
| Full (default) | Prepare every graph in the selected execution plan, including first replay and synchronization. Reset decoder state before returning. | No graph preparation during transcription. |
| Automatic | Prepare the common graphs. With C1 this prepares the only graph. | Prepare any missing graph on first use and retain it. |
| Lazy | Defer all graphs. | Prepare each graph once as needed. |
| Disabled | Skip graph preparation. | Use the eager decoder. |

An optional warmup call can finish preparing the remaining graphs before recording starts. Repeated calls reuse prepared graphs. Full preparation covers the active decoder configuration only. The initial Automatic policy prepares C2 through 1,024 positions, covering both M5.1 windows. Revisit that cutoff after measuring first-use delays.

**Startup and first-use benchmark.** The [initial constructor timings](benchmarks/native/m5-graphs.md#preliminary-preparation-costs) cover a resident model. Compare Automatic and Full against Lazy and Disabled with the same weights, workspace, kernels and polling policy. Run C1 and C2 separately. For C1, Automatic and Full should coincide.

1. Measure wall time from process start to ready and separately from decoder construction to ready with the model already loaded. Record the total time for the entire graph set, including library warmup, capture, instantiation, upload, first replay, synchronization and state reset. Report per-graph costs, peak and retained device memory, and the incremental cost over Disabled. Repeat in fresh processes and with a resident model.
2. Measure the first request and first visit to each capacity against the same requests on a warmed decoder. Exercise every boundary, including 2,048 and 4,096 capacity, since the [M5.1 windows](benchmarks/native/m5.md) only reach the 1,024 bucket. Report median, p95 and worst observed update delay, along with graph creation counts during generation. Verify zero new graphs under Full and exact eager output after warmup.
3. **Track cumulative time saved versus eager.** In fresh processes, measure time from startup through the first completed result and through the same sequence of N windows, for eager and Full. Report cumulative eager wall time minus cumulative Full wall time, including preparation exactly once per decoder, and the first sustained break-even point. Separate cold CUDA startup, model loading, decoder preparation and steady-state work. Repeat with the full audio pipeline when available. Check paced replay for missed update deadlines before making claims about streaming consistency.

**Make stopping testable.** First implement one eager decode step and a CPU policy oracle. Match upstream pedal bias, ID adjustment, EOS and removal of a boundary timestamp plus its event opener. Protect prompt tokens. Then move policy and counters on device. Compare polling every 1, 4 and 8 steps. A stop flag must prevent further writes, including KV writes beyond capacity. Check full sequences before graph capture. Experiment 4's deferred fixed span cannot substitute for a stopping implementation.

**M3 review Q3 · Decoder control.** Use GPU-owned token, position, valid length, counts and stop/error state with CPU scheduling and periodic polling as the baseline. Keep the eager CPU policy oracle. In M5, compare repeated single-step replay with a bounded CUDA Graph WHILE loop using the same device state and stop policy. Return control on termination, bucket boundary or step budget. Also test running to termination within a single full-capacity graph if supported. Measure host launches, synchronization, total time, time to publish updates and cancellation delay before selecting a default.

**M5.2 Q3 · Replay experiment.** Keep A, one token per graph launch, as the default. The [A/B/C comparison](benchmarks/native/m5-replay.md) holds polling fixed and compares A with fixed groups of four and a GPU loop capped at four iterations. A GPU loop must have a launch-local limit independent of token progress, a condition check after every iteration and a host progress check at each poll. A missing EOS must never be enough to keep the loop running. Larger groups, full-window device loops, cancellation and first-update latency remain separate questions.

**M5.2 Q4 · Graph ownership.** Each decoder owns its workspace, stream and graph executables. Keep captured pointers stable and share the immutable model across decoders.

**M5.2 Q5 · CPU polling.** Use C, a [fixed interval per request](docs/decoder.md#polling-by-workload). Start with one choice for diagnostics, four for interactive use, eight for delayed transcription and sixteen for offline processing. Retain the existing raw and guarded defaults of one and four. The GPU checks each choice for termination. The CPU checks cancellation before submission and between groups.

**M5.2 Q5 · Result publication.** Use B for live requests and A for offline requests. At each poll, publish the [live window preview](docs/decoder.md#live-window-previews) if the complete event prefix changed. Replace the previous snapshot so that a repetition stop can retract pedal events. Offline requests transfer the continuation once at the end. Both paths return one owned window result. The session owns revisions across windows, absolute time and commitment.

**M5.3 · Single-token attention.** The [eager profile](benchmarks/native/m5.md) put single-token cross-attention first. The original [split experiment](benchmarks/native/m53-attention.md) changed sustained endings. Keep it opt-in.

**M5.4 · Numerical consistency.** The [ordered kernel](benchmarks/native/m54-numerics.md) distributes independent dot products across blocks and preserves the native summation order. Default to it for cross-attention and self-attention buckets of 256 and above on the RTX 4050 Laptop GPU with full C2 and single-step replay. M5.4 left prefill unchanged. At M5.4 the CPU diagnostic mirrored the GPU reduction order and fused weighted sum. A near-tie on identical scores motivated the M5.6 selector work.

**M5.6 · Decoder review.** The [cold and warm profile](benchmarks/native/m56.md) supports full preparation for the measured workloads. The reviewed default for both precisions is [SelectionMath::aria](benchmarks/native/m56-numerics.md). It matches the warmed selector on the measured inputs. The approved changes on INT8 recording 87 are one velocity and the order of three simultaneous endings. Keep `SelectionMath::fused` for historical comparisons. The alternative LayerNorm and attention arithmetic remain diagnostic because some labeled event matches regress.

**M3 review Q5 · Layered decoder validation.** Aim for exact token parity in M4 against a reference using the same precision and prompt. Require exact indexing, packed weights, scales and policy decisions on identical logits. Use documented, operation-specific tolerances for activations and forced-token logits. For every free-generation mismatch, record the first divergence, the competing tokens, their score margins, the numerical error and the resulting event differences. Investigate before accepting a near tie.

Treat a confirmed musical parity regression as a release blocker even when numerical checks pass. Compare matched recordings individually and in aggregate against the reference and aligned MIDI. Check missing, extra and repeated attacks, sustained endings, velocity, pedal transitions and stuck notes. Use pedal-adjusted MIDI labels for note endings. Physical key-release scores are diagnostic only. Review individual failures even if aggregate F1 holds steady. Define acceptance thresholds on the validation set before using them to approve optimizations.

**M4 review Q1 · Parity target.** Aim for exact musical agreement with the matching reference and bounded numerical error. Keep strict token comparison for diagnosis. Report how often recordings differ, which events differ, and whether the differences hurt accuracy against aligned MIDI. Estimate the frequency of musical differences on independent performances before calling them rare. The twelve existing validation excerpts cannot establish a low failure probability. The acceptable rate remains open. The [M4 regressions](benchmarks/native/m4.md) still need resolution.

### Decision 4 · Kernel organization and hardware-aware dispatch

Keep model code behind thin operation interfaces that support fused operations. Use cuBLAS and cuFFT for standard workloads and selectively specialize CUDA kernels for known dimensions such as the 64-element attention head. Test and benchmark implementations independently through the same operation interfaces.

At initialization, check GPU compute capability, precision support and kernel resource requirements against the available implementations. Select validated defaults per operation and workload (prefill, single-token decode and any attention buckets). Allow explicit benchmark overrides subject to the same checks. Use a compatible fallback that preserves the requested precision or report which requirement the device cannot meet.

Resolve the kernel plan before sizing scratch storage and capturing graphs. Check the resulting memory budget against available VRAM. Within a decoder, eager diagnostic steps and captured decode use the same resolved plan. Keep device queries and candidate selection outside the token loop.

**Stretch goal.** Once multiple validated implementations exist, optionally benchmark a small candidate list per operation on the user's GPU. Cache results by device, driver, engine build, model, precision and workload. The first release requires no tuning run or generic kernel registry.

### Decision 5 · Prepared Safetensors

**Convert once.** A standalone converter reads the original Aria checkpoint, validates all 168 FP32 entries and normalizes the optional `_orig_mod.` prefix with collision checks. Combine self-attention Q, K and V in that order. For the 18 selected projections, write row-major INT8 values and separate FP32 scales, one per group of 128 weights along each row. Use symmetric range −127 to 127, round-to-nearest-even and Experiment 6's scale floor. Include the remaining model tensors at their validated precisions. Generate the BF16 comparison artifact from the original weights to preserve an independent reference.

**Load directly.** The initial runtime accepts a complete prepared Safetensors file. Validate the schema version, architecture, precision, layout, quantization metadata, tensor names, shapes, types and byte ranges before upload. An upstream checkpoint should produce a clear conversion instruction. Loading a prepared model requires neither the source checkpoint nor startup quantization. Keep the on-disk layout hardware independent.

**M3 review Q1 · GPU weight layout.** The loader converts the decoder's FP32 attention projections and vocabulary head to BF16 and retains only BF16 for those matrices on the GPU. Embeddings, LayerNorm parameters and quantization scales stay FP32. The 18 selected projections retain their prepared precision. The new device layout has independent offsets and tests against BF16 reference bytes. The prepared file schema remains unchanged. [M6](docs/m6.md) extends this policy to BF16 encoder convolution and dense weights, with FP32 positions and normalization.

**Measure startup.** Report one-time conversion separately from cold and warm time to ready, including file reads, validation and GPU upload. Consider automatic conversion and cache management later if startup measurements or user experience justify supporting the original checkpoint directly.

### Decision 6 · Layered C++20 API

Use `WindowTranscriber` as the reusable engine and `Session` for one recording through the [C++ API](include/orpheus/transcription.hpp). Keep model storage, workspace, CUDA and platform types private. The CLI is a library client. Defer language bindings until an integration needs them.

| Layer | Contract |
| --- | --- |
| File | Transcribe a recording into finalized events and completed notes. Export MIDI from committed events. |
| Session | Own one recording's timeline, prompt and musical history. For live use, accept buffered audio, publish revisions and flush the tail on finish. |
| Window | Run one synchronous request, optionally preview provisional events at polls, then return owned tokens, stopping information and optional timings. Keep this interface experimental. |

Implement window and offline transcription first. For live use, schedule synchronous calls on a worker. The audio callback only timestamps and buffers samples. The worker publishes ordered updates for the UI without holding up capture.

**M4 review Q2 · Sustained note endings.** Use Aria's predicted ending directly as the note's end time. It already accounts for sustain. Keep pedal predictions on a separate, revisable timeline. Leave physical key-release estimates, API fields and a specialized release model out of the initial design.

**Revisions.** Assign stable event IDs to note onsets, sustained endings and pedal changes. Link each onset and ending with a note ID so repeated strikes stay distinct. Insert, update or remove provisional events. Commit each surviving event once, after which it is immutable. An onset can be committed before its ending is known. Revising the pedal timeline alone must not extend a note a second time.

**Playback export.** Write [Standard MIDI Files](https://midi.org/standard-midi-files-specification) with Note On at the onset and Note Off at the sustained ending. Omit CC64 sustain messages from playback MIDI to avoid applying sustain twice. When the same pitch ends and restarts at the same timestamp, emit the old Note Off before the new Note On. Round-trip a repeated pitch under sustain and verify both note durations, event order and absence of CC64. Keep pedal predictions available for display and possible future [MusicXML pedal markings](https://www.w3.org/2021/06/musicxml40/musicxml-reference/elements/pedal/).

### Audio frontend

Use cuFFT for the 2048- and 800-point transforms with 160-sample hops. Match centered padding, final-frame exclusion, mel filters and shared log normalization. Validate 512 × 3000 features and 1500 × 768 encoder output before tuning. Prefer library GEMMs until profiles identify a reason to specialize.

## Build order and acceptance tests

Start with a working CMake build, CTest, a native benchmark convention and only the directories needed for the first working target. Add each component alongside its tests and benchmarks as the implementation progresses. Keep the existing research scripts and fixtures usable throughout.

1. **Windows toolchain, conversion and model loading.** Prove an x64 build can launch a CUDA kernel and link cuBLAS and cuFFT. The sibling engine's local CUDA tree contains nvcc and cudart but lacks those import libraries. Select a compatible full toolkit and MSVC pair. Adapt its safetensors reader and stream, buffer and event wrappers with local tests. No sibling paths or unsupported compiler flags in the build. Compare converted bytes and scales against Experiment 6. Test malformed files, incompatible schemas, loading without the source checkpoint and device round trips.
2. **Decoder from saved embeddings.** Use Experiment 1's short-0 and long-1 fixtures with one- and 439-token prompts. The stored encoder output is FP32 and first logits are BF16. Generate matching INT8 and BF16 reference traces before comparing native results. Verify one block, six blocks, prefill, forced next logits, cache reset and free generation. Report the first divergent token, logit error and top-two margin. Test silence, boundary removal, NaNs and the final cache slot.
3. **Audio to embeddings.** Compare silence, edge impulses and real music at the PCM, mel, convolution and encoder boundaries. Verify the complete WAV-to-events path with the same decoder tests.
4. **File to MIDI.** Test overlapping windows, sustained notes, repeated pitches, pedal, empty input and EOF. Read exported MIDI back in the Python test harness. Re-run the twelve labeled excerpts. Compare warm, cold, device and end-to-end times against a platform-matched baseline. Treat the 5.43 s WSL result as a reference. The 10× goal means 4.5 s on 45 s of audio.
5. **Paced replay before microphone integration.** Test 50 ms update requests with 100 and 150 ms lookahead. Measure p50/p95 first display and finalization delay, dropped samples, duplicates, revisions and deadline recall. Coalesce obsolete jobs while retaining uncommitted audio. A 50 ms update period at 1.355 ms per forced step allows at most 36 steps before encoder, prefill and policy costs. Re-decoding ten seconds of music every update is unlikely to fit. Evaluate delayed mode if the worker falls behind.

## Attention choices for offline and live transcription

[M8.1](benchmarks/native/m81.md) enabled ordered tiling for offline encoder and multi-row prompt cross-attention on the RTX 4050 Laptop GPU (SM 8.9). Only this candidate reproduced all tested native outputs.

Use compensated Tensor Core attention for both operations in live replay on this GPU. Retain regular Tensor Core attention as an explicit performance alternative. Compensation cost about 1 ms per matched update and reduced first-layer differences from native. Both Tensor Core variants changed some sustained endings. Keep the current preview baseline available for comparisons.

**M8.2 · Provisional updates.** Use [strategy A](benchmarks/native/m82.md) in the live replay path. Give the encoder the entire lookahead. Stop at the first four-choice poll with a complete event at or beyond the requested end. Filter to the current interval before appending history. The internal preview limit is opt-in. A budget stop is partial, so never use it to finalize an offline window. This rule matched the distinct events in every tested interval on fixed histories. Fewer duplicate starts changed some subsequent predictions on independent histories.

**M9 ? Live CLI.** The [microphone and file replay paths](docs/live.md) share the same preview session. Use miniaudio device I/O and keep allocation, sinc resampling, GPU work and console output out of the capture callback. A bounded queue supplies contiguous mono frames to the inference worker. Advance the clock by consumed samples. Coalesce late microphone updates and fail explicitly on overflow. Start with ten seconds of artificial left context. Rebuild the prompt from the last ten seconds and held state, retiring older events as the window shifts.

Keep preview-only storage bounded. Retain audio in memory for explicit WAV or MIDI output. When MIDI is requested, release preview resources before running the ordinary offline session. Retry unresolved gaps once with centered windows. Never convert a partial live preview directly to final MIDI.

## Decisions deferred until measurement

The [M8.2 paced replay](benchmarks/native/m82.md#paced-replay-and-accuracy) measured 100 and 150 ms lookahead in three-second sequences. Test longer sessions, rolling window shifts and delayed corrections to note endings and pedal before choosing a commitment policy. B preserved more distinct events with earlier timestamps than A and merits testing on the revision path. Prompt self-attention is a candidate for improving latency with long histories.

- **M7 audio resampling.** Use [CPU sinc resampling](docs/m7.md#resampling-quality-and-future-optimization) by default. Revisit a CUDA implementation if profiling shows a meaningful cost in the file or live pipeline.

- **M6 Q4.** Keep cuBLAS convolution, which took under 1 ms in the update control.

- **INT8 GEMV optimization deferred after [M5.5](benchmarks/native/m55-gemv.md).** Keep the current one-warp-per-row kernel for QKV and both MLP projections. Revisit when profiling the full audio pipeline shows how much these calls contribute to latency. Compare shared improvements such as prefetching and shape specialization against the saved baseline, and check exact native tokens before adoption.
- Whether short-context INT8 keeps the Experiment 3 onset scores. The Experiment 6 validation used full audio.
- Which C2 bucket sizes to retain after attention specialization.
- Whether to offer adaptive polling (Q5 option D). Compare fixed presets (C) with intervals adjusted to a target time between checks using measured decoder speed. Hold audio, model, graph configuration and token policy fixed. Verify equivalent output, then compare throughput, p95 and worst time between checks, cancellation delay and work queued past a stop across context lengths and GPUs.
- Startup amortization in complete file and live sessions. In [M8.0](benchmarks/native/m8.md#startup-and-cuda-graphs), Full and eager first-result times overlapped. Full recovered its preparation cost by the second control window in all three runs.
- Whether live preview needs a separate fast model. Keep provisional events revisable and export finalized events only.
