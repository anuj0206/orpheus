# M7 file transcription results

The default Windows INT8 path processed 360 seconds of audio in 16.44 seconds after model startup on an RTX 4050 Laptop GPU. All 12 files completed. The [paired results](m7-files.jsonl) include separate scores for opening, middle and final sections and both window boundaries.

## File comparisons

The [driver](files.cpp) reads the same 12 local MAESTRO validation excerpts as M6, each 30 seconds at 48 kHz stereo. One process per configuration loads the model and processes each file once. Timing covers file reading, conversion, the synchronous session, diagnostic copies and MIDI output. It excludes process startup, model and graph setup and the diagnostic JSON write. This is a single pass per mode, so close timing differences may reflect noise. The default mode took 2.08 seconds to prepare the model and graphs. Median file time was 1.18 seconds.

| Configuration | Calls | Audio speed | Onset F1 | Sustained ending F1 | Pedal F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| First 20 s, timeline, sinc | 24 | 21.90× | 99.32% | 93.53% | 89.17% |
| Direct token prompt | 24 | 21.57× | 99.32% | 93.50% | 89.39% |
| Aria prompt, aligned held order | 24 | 21.75× | 99.31% | 93.59% | 89.39% |
| Centered schedule | 36 | 19.98× | 99.29% | 92.96% | 87.91% |
| Miniaudio linear | 24 | 21.35× | 99.31% | 93.19% | 88.65% |
| Timeline, shuffled held order | 24 | 21.67× | 99.32% | 93.61% | 89.39% |

The [audit](m7_score.py) read all 72 Type 0 MIDI files back using mido. Every closed pair matched the session in pitch, velocity and rounded start and end time. All had one track, 500 ticks per quarter note, the expected duration and no sustain controller. No duplicate attacks were found. The 50 ms pitch or pedal direction matching counts were checked with a second assignment solver. Labels cover the full half-open 30 s excerpt. The final forced closures at EOF are excluded from the F1 intervals. These scores measure individual events and do not imply whole-note parity, identical velocities or success on unseen concert or microphone recordings.

- **Scheduling.** Keep first-20-second scheduling. Centering required 12 extra calls and 1.58 seconds of additional runtime. Both schedules scored 100% onset F1 in the ±250 ms regions around 10 s and 20 s. Full-file scores capture errors outside those small regions. Default onset F1 was 99.65%, 99.32% and 99.12% in the three successive ten-second regions. Ending F1 fell to 90.85% in the final region.
- **Prompts.** Same first-window audio and raw tokens were verified for all prompt comparisons. The [pinned reference](m7_prompts.py) used Aria's Python `_truncate_seq` and sorted the held prefix to remove ordering as a confounder. Its prompts differed from the structured path on all 12 inputs, with held sets differing on two. Eleven continuations changed. The direct-token path changed three prompts and three continuations. Direct editing took a median 0.012 ms per file versus 0.044 ms for the timeline. It cannot represent repairs absent from the raw tokens. Keep the timeline for coherent state. Python prompt preparation took a median 6.48 ms outside the native timings.
- **Ordering.** A seeded held-prefix shuffle changed nine continuations. It gained 0.07 percentage points on ending F1 and 0.22 on pedal F1. Retain deterministic ascending order pending a broader comparison.
- **Input.** The [conversion check](../../tests/reference/m7_input.py) compared all 12 inputs to the saved 16 kHz reference. The sinc path returned exactly 480,000 samples each time. Maximum file RMS error was 1.28 × 10⁻⁸ with sinc and 0.0258 with linear. Median file decode and conversion times were 82.4 and 107.5 ms in the separate check. Keep sinc. PCM24, PCM32, float WAV and FLAC matched the PCM16 control. The MP3 sample had zero measured lag and the same frame count. Other encoders may behave differently.

## Historical 45-second input and a full recording

The [long-input check](m7_long.py) verifies every overlap and the SHA-256 of the exact 45 seconds of 16 kHz PCM saved in [Experiment 1](../experiment1.md). On revision `5a704ac`, model preparation took 2.045 s, the first file took 2.092 s and the next three runs took 2.0594, 2.0616 and 2.0595 s. The warm median was **2.0595 s (21.85× real time)**, below the 4.5 s target. A separate run gave a 2.0740 s warm median. The historical [Experiment 6](../experiment6.md) INT8 result was 5.43 s under WSL. The native timings include file reading and MIDI writing. The platform and measurement boundaries differ, so this comparison cannot isolate engine speedup.

All 370 native attacks matched the saved Experiment 1 compiled Aria output by pitch within 50 ms. Aria also emitted one attack at 43.70 s. That attack was present when Orpheus processed the full recording. Future audio and preprocessing both differ in that comparison. This remains a parity discrepancy on the short input.

The [CLI](../../tools/transcribe.cpp) also processed the complete 374.62-second stereo 44.1 kHz local fixture `upstream/tests/test_data/maestro.wav`. It used 37 calls with no retries or gaps. Model setup took 1.95 s, transcription 16.17 s (23.17×), including 15.31 s in window inference. Reading back the exported MIDI verified all 2,414 note pairs against the transcript. This checks export fidelity, not transcription accuracy against labels.

## Recovery and boundaries

The [session tests](../../tests/session.cpp) simulate incomplete requests, ring wraparound, prompt overflow, retries, explicit releases at deadlines, cancellation, missing endings and consecutive pitch strikes. The [CLI tests](../../tests/reference/m7_cli.py) cover lossless and compressed files with Unicode paths, active final five seconds on 25 s inputs, invalid files, overwrite protection and digital silence. An 82 s test with a silent lead and tail initially encountered a pedal loop after a filter tail in the preceding ten seconds. Rechecking the realigned retry input allowed exact silence bypass with no active notes or pedal. It then finished with five calls, zero gaps and no attacks during the quiet tail.

See the [targeted retry experiment](m7-recovery.md) for the live candidate. The file measurements do not validate real-time capture or adaptive silence thresholds on noisy microphones.

## Reproduction

Use the [Release build and CUDA environment](../../docs/development.md), local M6 validation data, the pinned upstream checkout and the reference Python environment including soundfile, mido, scipy, safetensors and ariautils. Only aggregate results belong in version control.

~~~powershell
cmake --build --preset release
ctest --preset release
python tests/reference/m7_input.py
python tests/reference/m7_cli.py
$inputs = (Get-ChildItem build/experiment3/*.wav).FullName
foreach ($mode in 'timeline','tokens','centered','linear','shuffle','reference') {
    if ($mode -eq 'reference') { python benchmarks/native/m7_prompts.py }
    & build/native/release/orpheus-files.exe build/piano-int8.safetensors build/m7/files $mode @inputs
    if ($LASTEXITCODE) { throw "Failed $mode" }
}
python benchmarks/native/m7_score.py
python benchmarks/native/m7_long.py
~~~

The 12-file measurements used revision `7b3cf88`, Windows Release, NVIDIA driver 582.05 and the Balanced power plan. The subsequent realignment safeguard affects the repetition recovery path. No comparison file needed a retry.
