# Aria-AMT inference engine proposal

This is the initial research plan. The [current architecture](ARCHITECTURE.md) incorporates the six experiments and supersedes the proposed implementation order below.

Build a standalone C++20/CUDA piano transcriber for one RTX 4050 Laptop GPU. First reproduce file transcription. In parallel, use recorded audio to determine how soon a player can see reliable notes. Keep delayed MIDI export useful even if live preview needs a second model.

## What we know

Reference revision [a1ab73f](https://github.com/EleutherAI/aria-amt/tree/a1ab73fc901d1759ec3bc173c146b3c6a3040261), piano-medium-double-1.0, batch one.

- [Audio](https://github.com/EleutherAI/aria-amt/blob/a1ab73fc901d1759ec3bc173c146b3c6a3040261/amt/audio.py) uses two active mel banks, 384 + 128 channels. The log floor depends on the whole window's maximum. A louder new attack can change old normalized values. Centered FFTs also make the last frames sensitive to padding.
- [Inference](https://github.com/EleutherAI/aria-amt/blob/a1ab73fc901d1759ec3bc173c146b3c6a3040261/amt/inference/transcribe.py) advances 10 seconds per 30-second window. [Segmentation](https://github.com/EleutherAI/aria-amt/blob/a1ab73fc901d1759ec3bc173c146b3c6a3040261/amt/data.py) starts at file time zero. The first window has no previous musical prompt. Later windows reuse shifted events, with a cutoff near window time 20 s. A note near the start of the middle ten seconds can wait nearly 20 seconds for the full window.
- The [cached decoder](https://github.com/EleutherAI/aria-amt/blob/a1ab73fc901d1759ec3bc173c146b3c6a3040261/amt/inference/model.py) prefills a prompt and uses self- and cross-attention caches. Inference also scales pedal-off logit 389 by 1.05, recalculates token IDs near the winning bin, and reconciles silence and window boundaries.
- Our [probe](benchmarks/probe.py) starts audio at window second 10, recomputes the entire prefix, uses raw argmax and stops early. Its [1.2 s case](benchmarks/sweep.jsonl) reached 512 tokens. Neither the cause of repetition nor the achievable latency is known.

## Experiment order

### 1. Establish a trustworthy reference

Use a separate upstream-compatible Python environment. Save exact dependency versions, checkpoint hash, GPU, driver, precision, power mode, seeds, input sample ranges and raw per-run data. Keep the original probe unchanged.

1. Run stock file inference on silence, a short musical excerpt and a 45 s excerpt spanning multiple windows. Save PCM, mel, encoder output, prompt, first-step logits, selected tokens, stop reason and reconstructed events per window. Capture both raw and reconciled events.
2. Replay the 1.15, 1.20, 1.30 and 2.00 s cutoffs with identical padded PCM and BOS. Compare full-prefix and cached logits on **the same forced tokens** at matching precision. Find the first divergent step. Then enable upstream token selection, stopping and silence handling separately. Compare start-at-zero with ten seconds of left padding last.
3. Log repeated subsequences, pedal tokens, timestamp regressions, EOS, token caps and wall-clock timeouts. Distinguish a slow token from generating too many tokens. Keep failures in the denominator.

Exit when a fresh run reproduces the fixtures and each difference from the probe is localized or recorded as unresolved. Use stock output as the compatibility target and aligned MIDI as the accuracy target.

### 2. Measure the value of future audio

Start with 12 ten-second scoring intervals from at least six [MAESTRO v3](https://magenta.tensorflow.org/datasets/maestro) validation performances. Choose intervals before inference using MIDI density and pedal activity. Cover silence, repeated pitches, sustained chords, fast runs and quiet attacks. Keep test performances separate. Record IDs and offsets without committing recordings.

For each interval use the same ten seconds of real history. Score only the middle ten seconds. Hold the prior prompt fixed across variants, derived from audio available before the interval. Never copy a prompt obtained with future audio into a live trial. Run a separate cold-start case.

- Divide the scored interval into 250 ms bins. For each bin ending at t, cut raw audio at t + L before resampling and right-pad the rest of the fixed window. Sweep L = 0, 50, 100, 250, 500, 1000, 2000 ms plus full context. Score events in that bin only. This measures the extra context after a bin, with up to 250 ms additional wait within it.
- Screen two contrasting intervals first. Refine promising settings with 50 ms bins, then run continuous replay with the system's own prior predictions. Test whether a cutoff moved to a different window position changes results.
- Match one-to-one by pitch within 50 ms, maximizing matches then minimizing absolute timing error. Match across adjacent bins after joining predictions. Count duplicates as false positives. Report precision, recall, onset F1, timing errors, velocity MAE on matches, key-release error and pedal transitions separately. Track false notes per minute of silence. Report per-piece results and paired differences against full context and stock offline.

Choose the shortest lookahead within five absolute onset-F1 points of stock on validation, examining dense passages separately. If even 2 s fails, extend the sweep toward offline context. Do not optimize CUDA to solve missing evidence.

### 3. Find the bottleneck on this laptop

Use identical inputs and prompts at batch one. Measure cold start separately, warm up five times, then collect at least 30 trials per representative case. Use more samples for tail estimates. Compare eager cached inference with compilation where supported. Record failures and peak allocated and reserved VRAM.

| Measurement | Decision it informs |
| --- | --- |
| PCM conversion, upload, FFT, mel, normalization | Whether incremental raw features merit work |
| Convolutions and encoder blocks | Whether shorter physical sequences merit a separate accuracy study |
| Prompt prefill and cross-attention projections | How much history to retain |
| Per-token decode, selection, synchronization and token count | Whether to prioritize execution overhead or runaway generation |
| Event reconciliation, transfer, queue wait | Whether the host or scheduling dominates |

Use CUDA events for GPU phases and a monotonic host clock for end-to-end latency. Avoid per-kernel synchronization in primary timing runs. Compare fixed token traces for execution cost and free generation for user-visible performance. Report audio seconds per wall second separately for non-overlapping file duration.

### 4. Replay as a stream before adding a microphone

Feed timestamped PCM at real speed. Try update intervals of 50, 100, 250 and 500 ms. Use one in-flight job and coalesce pending updates to the newest available audio. Retain all uncommitted history and record skipped updates, gaps and overruns. Flush the tail explicitly. Compare immediate preview against commitment after two agreeing updates and a fixed delay.

For each matched onset record the actual publication time minus the MIDI onset, separately for first display and final commitment. Count retractions, corrections, stuck notes, misses and the fraction of all true notes delivered within each deadline. Report p50/p95 and worst stalls over ten minutes. Never infer live latency from the model's predicted timestamp.

Example budget for a 250 ms preview with 100 ms required evidence and up to 50 ms scheduling wait leaves 100 ms for capture, queueing, computation and display. A serial worker taking 90 ms per job still cannot sustain a 50 ms cadence. Measure both latency and achieved update rate.

Proposed goals are p95 preview under 250 ms with onset F1 within five points of offline, ten minutes without lost audio, offline throughput above 10x and peak GPU memory below 2 GiB. If preview misses, report the fastest stable delayed mode. Evaluate a lightweight provisional detector only if the player needs faster feedback than Aria can provide.

## Proposed native engine

One model-specific library, one file CLI, later a replay driver and microphone adapter. Keep Python for fixtures and evaluation. Avoid a generic graph compiler until another model needs it.

| Boundary | Responsibility and lifetime |
| --- | --- |
| Model | Immutable validated tensor map and GPU weights shared across sessions. Normalize the checkpoint prefix once and validate every name, shape and dtype. |
| CUDA workspace | One stream, reusable allocations, cuFFT plans, cuBLAS handles, events and scratch per worker. Start with library kernels. |
| Frontend | Canonical mono 16 kHz PCM to 512 x 3000 normalized mel features. Track the absolute sample origin separately from window positions. |
| Encoder | Two convolutions, positional features, six bidirectional blocks and final norm to 1500 x 768. |
| Decoder | Six layers, 3419 logits. Prefill then step one token at a time. Own cache lengths and a window generation ID. Keep selection policy independently testable. |
| Transcription session | Prompt, active keys, pedal, sample clock, event merging and final flush. Own musical state across windows. |
| Playback or file driver | Supply PCM and scheduling policy. Consume timestamped events. MIDI export consumes finalized events. A UI can also subscribe to revisions. |

Use the previous neural-audio-inference-engine weights reader, Context, Buffer and Event as starting points after reviewing dependencies. Keep the new build self-contained. Do not import RVQ or speech generation code.

**Cache rule.** Reuse decoder KV within a fixed encoded window. On audio change, rebuild cross-attention KV and re-prefill the prompt. Later decoder layers depend on earlier cross-attention, even for identical text tokens. Sliding positions and bidirectional attention invalidate naive encoder reuse. First try caching raw spectral frames away from boundaries, then renormalize. Compare every optimization to full recomputation.

At batch one with two-byte elements, six layers of K and V at width 768 require 72 MiB for 4096 text positions and about 26.4 MiB for 1500 audio positions. This excludes weights, scratch, masks, allocator overhead and driver memory. Measure before prioritizing quantization.

## Implementation checkpoints after planning

1. Freeze reference fixtures and the evaluation protocol. Confirm a repeated run and compare the two decoder paths.
2. Load all tensors and reproduce the frontend from canonical PCM. Check silence, a boundary impulse and real music. Compare max and RMS errors per stage.
3. Validate convolution outputs, one encoder block and then all blocks. Record numerical tolerances from matched-precision references before tuning.
4. Verify forced-prefix logits, cached steps, cache reset and token selection. Inspect top-two margins at the first free-running mismatch.
5. Match single-window events, then multi-window sustained notes, repeated strikes, pedal and EOF. Deliver file-to-MIDI CLI.
6. Profile and optimize the largest measured cost. Add replay using the selected lookahead. Defer CUDA graphs, low-bit weights, microphone capture and UI until their prerequisites pass.

Useful comparison for the replay design is [AtPiano's latency and quality work](https://github.com/kzahel/atpiano/blob/main/docs/topics/acoustic-transcription-latency-quality.md). Its hardware and model timings do not establish targets for this engine.
