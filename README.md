# Orpheus

Orpheus transcribes piano performances with a native C++20/CUDA implementation of Aria-AMT on Windows. It supports live microphone previews, paced file replay and offline MIDI export.

Follow the [native build](docs/development.md) and [model preparation](docs/model-format.md) instructions once. Run these commands from PowerShell in the repository root.

## Play live

~~~powershell
.\orpheus.cmd
~~~

Wait for **READY**, press **Space** and play when **REC** appears. The transcript reads left to right. Press **Space** again to review the full take. Use **←** and **→** or the mouse wheel to scroll, **Home** and **End** to jump, and **C** to switch between chords and individual notes.

Save refined MIDI with **S** or a WAV with **W**. Files get unique names in the current folder. Press **Space** to replace the in-memory take or **Q** to quit. Unsaved takes are discarded.

For a specific microphone, use `.\orpheus.cmd live --list-devices` and then `.\orpheus.cmd live --device N`. For automatic single takes and event logs, the existing commands still work.

~~~powershell
.\orpheus.cmd live -o "take.mid"
.\orpheus.cmd live --replay "practice.wav" --events
.\orpheus.cmd live --help
~~~

Use `--save-wav take.wav` to keep the audio from a single take. See the [live CLI guide](docs/live.md) for controls, timing, output behavior and limitations.

## Transcribe a recording

~~~powershell
.\orpheus.cmd transcribe "performance.wav" -o "performance.mid" --json "performance.json"
.\orpheus.cmd --help
~~~

Use WAV, FLAC or MP3 at 16–96 kHz, mono or stereo. The launcher uses the Release executable and the local prepared INT8 weights. Use `--model` for a different prepared file. JSON is optional. MIDI retains the predicted sustained note endings. Pedal changes are in JSON. See the [file and session APIs](docs/m7.md) and [M7 results](benchmarks/native/m7-files.md).

## Performance

The [GPU portability audit](benchmarks/native/hardware.md) compares the generic fallback and device-specific optimizations on the same GPU. It includes a reusable profiling command, kernel resource measurements and a proposal for tuning across NVIDIA GPUs.

[M8.4](benchmarks/native/m84.md) enabled packed QKV and tuned cuBLASLt for live preview on the tested RTX 4050 Laptop GPU and library version. Median INT8 inference fell from 24.32 to 23.14 ms on paired replay. All 720 updates matched the previous tokens and completed within 50 ms. CUTLASS fusion remains experimental.

[M8.3](benchmarks/native/m83.md) enabled compensated prompt self-attention for live preview and ordered tiling for offline transcription on the RTX 4050 Laptop GPU. Compensated attention reduced median INT8 inference from 27.71 to 24.27 ms on paired replays. Feeding its predictions back changed events in 20 of 720 intervals. Ordered tiling preserved every checked token. Other GPUs retain the reference prompt self-attention kernel.

[M8.2](benchmarks/native/m82.md) measured 22.68× real time for offline transcription on an RTX 4050 Laptop GPU. The experimental live preview took 28.77 ms per update at the median. In short replays of recorded PCM with 100 ms lookahead, 95% of matched notes were ready within 192 ms of their labeled onset. Sustained endings and pedal changes were less accurate than offline.

The [M8.0 pipeline profile](benchmarks/native/m8.md) measured 21.93× real time on 12 recordings with a resident INT8 model on an RTX 4050 Laptop GPU. An isolated 50 ms update took 139 ms at the median before adding audio lookahead or queueing. Encoder attention and prompt processing account for most of the cost of a short update.

[M8.1](benchmarks/native/m81.md) measured a 1.47× speedup for one encoder attention call with ordered tiling. Offline transcription now uses this kernel for encoder and multi-row prompt cross-attention on the RTX 4050 Laptop GPU. All 12 validation files produced identical MIDI. Other GPUs retain the reference implementation. In simulated INT8 updates, ordered tiling took 100 ms at the median. The experimental Tensor Core kernel took 41 ms and changed some sustained endings.

## Future product ideas

**Practice with sheet music.** Let pianists upload a score, play through it, and receive a performance grade with feedback by measure. Align the transcription to the score as the player speeds up or slows down. Highlight missed, extra, or incorrect notes and rhythm differences. Flag uncertain detections for review so transcription errors don't unfairly lower the grade.

## Earlier milestones

M4 [runs the decoder](docs/decoder.md) on saved Aria encoder features in INT8 and BF16. The [benchmark and parity report](benchmarks/native/m4.md) records known differences from upstream. The [experimental M6 window API and CLI](docs/m6.md) transcribe up to 30 seconds of 16 kHz mono PCM or WAV into timed events. See the [M6 validation](benchmarks/native/m6.md) and [final numerical review](benchmarks/native/m6-closeout.md) for the remaining token and pedal differences.

[M5.0](benchmarks/native/m5-parity.md) traces the two open musical discrepancies through matched token histories. [M5.1](benchmarks/native/m5.md) measures the eager decoder. [M5.2](benchmarks/native/m5-graphs.md) compares a full-capacity graph (C1) with the default bucketed graphs (C2). The [replay experiment](benchmarks/native/m5-replay.md) tests single steps, fixed groups of four and bounded GPU loops.

[M5.3](benchmarks/native/m53-attention.md) found faster split attention that changed sustained note endings. [M5.4](benchmarks/native/m54-numerics.md) preserves the original order of additions. It matched all 19,603 native choices and is enabled for the RTX 4050 Laptop GPU with the default graph settings. The same study checks CPU, CUDA and Aria token selection on identical scores.

[M5.5](benchmarks/native/m55-gemv.md) profiles the three single-token INT8 projections under CUDA Graph replay. [M5.6](benchmarks/native/m56.md) compares warm latency, startup, GPU memory and time to the first result across eager, graphs and ordered attention.

The [M5.6 numerical review](benchmarks/native/m56-numerics.md) covers 42,063 selector decisions and all 24 labeled windows. M5 concluded with the Aria selector as the default for INT8 and BF16. It matches the warmed reference on the checked rows. Broader changes to the model math remain experimental because they lost sustained-ending matches.

The six experiments below use a separate research environment on an RTX 4050 Laptop GPU. See the [Orpheus engine design](ARCHITECTURE.md) and [original research plan](PLAN.md).

[Experiment 1 results and reproduction](benchmarks/experiment1.md) cover upstream eager and compiled inference, saved reference tensors and the repeated pedal-token failure.

[Experiment 2 pilot](benchmarks/experiment2.md) measures onset accuracy as a function of available future audio on two MAESTRO validation excerpts.

[Experiment 3](benchmarks/experiment3.md) expands the lookahead sweep to 12 recordings, 1,035 attacks and 50 ms updates, including note endings and pedal changes.

[Experiment 4](benchmarks/experiment4.md) profiles compiled decoder kernels, host synchronization and cache capacity on the RTX 4050.

[Experiment 5](benchmarks/experiment5.md) measures hardware counters, CUDA GEMV alternatives and the effect of BF16 weight storage on transcription.

[Experiment 6](benchmarks/experiment6.md) compares stock, BF16, INT8 and packed INT4 decoder projections on complete files and 12 MIDI-aligned excerpts.

## Reproduce from the repository root

The local run reused the sibling neural-audio-inference-engine Python environment with CUDA PyTorch, torchaudio and safetensors. Use matching PyTorch and torchaudio 2.8 builds. Only use trusted upstream code.

~~~powershell
git clone https://github.com/EleutherAI/aria-amt.git upstream
git -C upstream checkout a1ab73fc901d1759ec3bc173c146b3c6a3040261
curl.exe -fLsS https://huggingface.co/datasets/loubb/aria-midi/resolve/main/piano-medium-double-1.0.safetensors -o piano.safetensors
../neural-audio-inference-engine/.mimi/Scripts/python.exe benchmarks/probe.py --cutoffs 1040 1100 1150 1200 1300 2000 4000
~~~

Optional local compatibility check via benchmarks/build.cmd requires VS 2026 Build Tools and the sibling checkout with its CMake-fetched nlohmann JSON headers. It checks the 168-entry index and reads four tensors using that project's C++ reader.

## Reading the measurements

The probe takes a 16-bit PCM WAV prefix, resamples it to 16 kHz and places it after 10 seconds of silence in a 30-second window. It recreates the two mel branches and uses upstream model.py with greedy full-prefix decoding, without KV caching or the official transcription pipeline. Notes are [milliseconds from recording start, MIDI pitch, velocity]. Compute time includes mel features, encoder and decoding, excluding file input, resampling and padding. First run is cold. Single observations only.

- benchmarks/smoke.jsonl records the original unguarded run. The 2 s prefix produced spurious notes at 7.02 s.
- benchmarks/sweep.jsonl stops at the first timestamp at or beyond the cutoff, EOS or 512 tokens. This heuristic may miss events. The 1.2 s run still reached the cap in 8.89 s.
- On upstream maestro.wav the 1.15 s prefix matched the first two pitches and timestamps of the 4 s prefix. The 1.10 s prefix returned neither. These are model comparisons on one opening, without aligned ground truth. They establish neither accuracy nor live latency.

Before choosing an architecture, compare multiple excerpts against aligned MIDI and official offline outputs, measure repeated warm timings and token-limit frequency, and separate time waiting for evidence from processing delay.
