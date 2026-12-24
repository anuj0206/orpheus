# M7 recovery after a decoder budget stop

**Keep C with B fallback offline.** D saved substantial time after late interruptions, but only 3 of 36 distinct cases reproduced the uninterrupted tokens. One case lost a sustained ending. No runtime defaults changed.

## What we measured

The [native probe](recovery.cpp) ran 12 local [M6 validation inputs](m6.md) on the RTX 4050 Laptop GPU with INT8 weights and the offline polling preset. Each input has 30 seconds of audio and a fresh prompt. An untimed complete decode warms the path and determines the step count. The probe interrupts a new decode at 25%, 50% or 75% of those steps. These percentages describe decoder work, not elapsed audio.

Each pair shares the same interrupted attempt. Both strategies lift the step budget, rerun the frontend and encoder and use identical PCM. C restarts with the original prompt. D copies the original prompt, appends only complete usable events and generates the remaining tokens. It discards any partial event and joins the two results once. Only the test harness sees the uninterrupted output. No saved KV cache or embeddings are reused.

## Timing

The [aggregate results](m7-recovery.jsonl) include three paired runs per input and cut, alternating retry order. Host time covers the synchronous native calls and D's prefix handling. It excludes loading, graph setup, scoring and file I/O. Total time includes the interrupted attempt. Savings are medians of paired percentage reductions. Times are pooled across 36 pairs per row, so p95 includes differences in musical density.

| Stop | C retry median / p95 (ms) | D retry median / p95 (ms) | Retry saved | Total saved |
| ---: | ---: | ---: | ---: | ---: |
| 25% | 632 / 1,318 | 521 / 1,068 | 17.8% | 13.0% |
| 50% | 631 / 1,317 | 402 / 800 | 36.3% | 23.0% |
| 75% | 632 / 1,317 | 279 / 522 | 55.5% | 31.4% |

D was faster in 107 of 108 pairs. At 75%, the median GPU time for audio and prefill increased from 96 to 133 ms while decoding fell from 534 to 145 ms. Even the late retry took hundreds of milliseconds. This experiment does not establish a live deadline.

## Correctness

C reproduced the uninterrupted result in all 108 retries. The controls also matched the local M6 traces. D completed all retries and repeated deterministically. Of 36 unique input and cut combinations, 24 stopped inside an event. The probe verified the interrupted token prefix against uninterrupted inference before comparing retries.

| Stop | Exact tokens | Same events ignoring order | Onset F1 | Sustained ending F1 | Pedal F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| C / uninterrupted | 12/12 | 12/12 | 99.32% | 94.49% | 88.95% |
| D at 25% | 0/12 | 3/12 | 99.32% | 94.39% | 90.00% |
| D at 50% | 0/12 | 4/12 | 99.32% | 94.59% | 88.95% |
| D at 75% | 3/12 | 6/12 | 99.32% | 94.54% | 88.95% |

Exact comparisons cover the entire continuation. Ten cases changed token order but kept the same event multiset including timestamps, velocities and multiplicity. Across all 36 cases, 8 changed attack timestamps, 15 changed velocity values, 18 changed sustained endings and 11 changed pedal events. Categories overlap. Recording 1159 at 75% had one fewer ending. Rebuilding the prefix changes how the decoder computes history, so the same tokens in the prompt do not guarantee identical subsequent predictions.

The [audit](summarize_recovery.py) scores seconds 10–20 against 1,035 aligned attacks with the existing 50 ms tolerance. It cross-checks matching counts with an independent assignment solver. D gained or lost no matched attack and added no duplicate attacks in that interval. It lost one matched ending at 25%, gained one at 50% and exchanged one loss for one gain at 75%. The same aggregate F1 can conceal individual changes.

The real silence fixture triggered the repetition guard at 32 steps with no usable events. The probe rejected a targeted budget restart for that case, an incomplete opener and a simulated full prompt. Additional single-run checks on the short fixture and the 439-token continuation prompt completed at all three cuts. The short control matched all three times and the continuation matched only at 75%.

These tests isolate **budget exhaustion on unchanged audio**. Appending events to a prompt cannot free exhausted context. A genuinely shifted window requires rebuilding held state, aligning time and checking boundary duplicates. Those tests, recovery from actual loops, partial delivery after failed recovery and paced live replay remain part of M7 and live validation.

## Reproduce

Use the [Windows Release environment](../../docs/development.md) and existing [M6 local fixtures and traces](m6.md). The commands below use the recorded revision, driver and power plan. Update the metadata for another machine. Keep raw output under the ignored build directory.

~~~powershell
cmake --build --preset release --target orpheus-recovery
New-Item -ItemType Directory -Force build/m7 | Out-Null
$inputs = (Get-ChildItem build/m6/*.safetensors | Where-Object { $_.BaseName -match '^[0-9]+$' }).FullName
& build/native/release/orpheus-recovery.exe build/piano-int8.safetensors 3 build/m6/silence-0.safetensors build/m56/all @inputs |
    Set-Content -Encoding ascii build/m7/recovery-int8.jsonl
if ($LASTEXITCODE) { throw "Recovery probe failed" }
python benchmarks/native/summarize_recovery.py build/m7/recovery-int8.jsonl --revision b7ec50e --driver 582.05 --power Balanced
& build/native/release/orpheus-recovery.exe build/piano-int8.safetensors 1 build/m6/silence-0.safetensors build/m4 build/m6/long-1.safetensors build/m6/short-0.safetensors |
    Set-Content -Encoding ascii build/m7/controls-int8.jsonl
~~~
