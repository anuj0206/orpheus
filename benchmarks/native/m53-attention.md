# M5.3 · Single-token attention on the RTX 4050 Laptop GPU

The [M5.4 follow-up](m54-numerics.md) resolves the CPU/GPU discrepancy below and evaluates a separate kernel that preserves native token choices. This report describes the original split experiment.

**Keep the reference kernel as the default.** The combined candidate reduced median INT8 decoder time by 27.3% on the short window and 32.2% on the long window. It passed the [latency targets](../../docs/single-token-attention.md) and failed the token and musical requirements. Cross-attention alone also failed parity. No GPU received a new default.

[Design decisions](../../docs/single-token-attention.md) · [Timing summaries](m53-attention.jsonl) · [Per-window differences](m53-parity.jsonl) · [Matched histories](m53-audit.jsonl) · [CUDA source](../../src/cuda/kernels/attention.cu)

## Decoder timings

Windows x64 Release, batch one, resident model, full C2 preparation, one token per graph, guarded generation, poll four. The benchmark rotates the reference, cross-only and combined variants. Times include audio KV preparation, prefill, generation and output transfers from saved encoder features. They exclude model loading, graph preparation, audio encoding, microphone capture and UI publication.

| Model and window | Reference median ms | Cross only ms | Combined ms | Reference → combined p95 ms | Combined median reduction |
| --- | ---: | ---: | ---: | ---: | ---: |
| INT8 short | 93.99 | 68.85 | 68.33 | 96.86 → 71.09 | 27.3% |
| INT8 long | 640.00 | 495.84 | 433.67 | 643.11 → 437.04 | 32.2% |
| BF16 short | 114.71 | 89.71 | 89.54 | 117.49 → 90.60 | 21.9% |
| BF16 long | 751.44 | 606.58 | 543.32 | 754.16 → 548.23 | 27.7% |

The combined variant won all 36 paired INT8 rounds per window. Nearest-rank p95 is the 35th of 36 samples, or the maximum in the 12-round BF16 control. Both short runs used 85 choices and both long runs used 499. Long-window tokens differed, but steps, scheduled choices, polls and graph bucket counts matched. The separate 64-choice controls matched tokens in both precisions. For INT8 those controls took 68.83 → 49.87 ms on short and 108.40 → 83.09 ms on long. Repeat on other GPUs before making general hardware claims.

## How the configuration was chosen

The operation sweep rotates eleven configurations over synthetic BF16 inputs. A sample averages four graph replays, each processing six different layer caches. Timings include the merge. The median uses eleven samples. The same inputs are reused, so these figures are sensitive to cache residency. Each candidate must match the reference within the operation tolerance before timing.

For 1,500 audio positions the reference took 90.84 µs. The best single block used 256 threads and took 87.81 µs. Eight blocks per head with 256 threads each took 32.55 µs, including the merge. The nine-round cross-only decoder comparison on INT8 long was 636.34 ms for the reference, 629.24 ms for one block and 494.30 ms for eight. Most of the gain came from splitting.

| Self-attention bucket | Threads × blocks per head | Evidence |
| --- | --- | --- |
| 128 | 256 × 1 | Avoid a second launch for the common short histories. One block led at 32 and 64 positions. Four blocks won at 128. |
| 256 | 256 × 4 | Fastest median at 129, 192 and 256. |
| 512 | 256 × 8 | Led at 439 and 512. Four blocks led at 257 by 0.04 µs. |
| 1,024 through 4,096 | 256 × 8 | Led across the sampled lengths in these buckets. |

Only the short and long window shapes have integrated latency measurements. The 256, 2,048 and 4,096 buckets rely on the operation sweep. The selected plan adds 25,344 bytes for 96 FP32 partial vectors and their peak and mass, plus two alignment bytes after the logits. One allocation serves both attention kinds and all layers. The original 166.90 MiB explicit workspace remains unchanged for the reference.

## Musical parity

The [M4 scoring procedure](../../docs/decoder.md#check-against-aligned-midi) checks the same twelve source-verified recordings in both precisions, scoring seconds 10–20. Fresh reference generation reproduced the frozen M4 output for all 24 cases. These are matched event counts against the labels. A timing shift can lose a match even when the predicted event count stays constant.

| Model and event | Native reference | Cross only | Combined |
| --- | ---: | ---: | ---: |
| INT8 attacks | 1,023 | 1,023 | 1,023 |
| INT8 sustained endings | 971 | 970 | 968 |
| INT8 pedal | 171 | 169 | 171 |
| BF16 attacks | 1,023 | 1,023 | 1,023 |
| BF16 sustained endings | 972 | 970 | 969 |
| BF16 pedal | 171 | 168 | 168 |

INT8 ending F1 fell from 94.69% to 94.39%. The combined variant lost one ending match each on 1159, 1274 and 827. BF16 lost one ending match each on 1159, 534 and 827, plus two pedal matches on 1159 and one on 827. The original [M5.0 release blockers](m5-parity.md) remain separate. The combined candidate changed tokens on all twelve INT8 validation windows and eleven BF16 windows. The fixed short and guarded silence probes matched in both precisions. The first changed long-window choices were 279 in INT8 and 85 in BF16, indexed from zero.

The per-window report compares complete events by type, pitch or pedal direction, then occurrence. It includes the whole generated prefix. A large shift between occurrences does not establish that they are the same physical note. The label-based scores above use the independent assignment check in the evaluation interval. Raw token sequences stay under `build`.

## Where choices diverged

The audit runs the native reference, replays its complete choice history through the candidate and compares GPU selections on the two sets of logits. The path includes trimmed boundary choices. Each step has identical preceding tokens and uses its own model activations. Each report lists the step, choice types, maximum score difference and whether the winning ID before the weighted adjustment stayed the same.

| Labeled windows | Reference choices | Changed on identical history | Of those, unchanged winning ID |
| --- | ---: | ---: | ---: |
| INT8 | 9,187 | 56 | 10 |
| BF16 | 9,184 | 48 | 5 |

The INT8 long fixture had one changed decision on identical history. At step 279 the highest-scoring ID was the same, but the weighted timestamp changed. Free generation differed in 14 token slots. Later differences in a free run can follow from one earlier choice. The experiment changes both dot-product and softmax reduction order. It does not isolate which operation first changes the result.

On INT8 recording 87 at zero-based step 518 the CPU policy oracle chose an ID one higher than the reference GPU policy from identical reference logits. This occurred on the existing implementation. The audit records it separately and checks that isolated GPU policy replay reconstructs the native path. The [subsequent selector experiment](m54-numerics.md#why-the-selectors-disagreed) identified the rounding difference and corrected the CPU check.

The candidate passed both fixed numerical regression suites. The five M5.0 upstream probes still reported differences. All 19 Release tests passed including reference and optimized attention, replay parity under matched plans, and a forced prefix crossing a C2 boundary. Compute Sanitizer reported zero errors for memory, initialization and synchronization checks on `test_attention`. The targeted race check was limited to 20 decode launches.

**Next experiment for review.** Isolate changes in dot-product order from changes in softmax accumulation on identical model-derived inputs. Re-run the first disagreements on identical prefixes and the full musical comparison before considering a default change.

## Reproduce

Use the [Windows developer environment](../../docs/development.md) and the saved M4 fixtures, models, validation recordings and probe inputs from [decoder validation](../../docs/decoder.md). Run timing separately from all other GPU work. The first plan entry is cross-attention. The next six give the self-attention settings for C2 in ascending bucket order. A lone entry leaves self-attention on the reference. Each entry is `threads x splits` without spaces, or `ref`. Use `--attention` before the decoder action to exercise the experimental plan explicitly.

~~~powershell
cmake --build --preset release
ctest --preset release
$attn = ".\build\native\release\orpheus-attention.exe"
$decoder = ".\build\native\release\orpheus-decoder.exe"
$plan = "256x8,256x1,256x4,256x8,256x8,256x8,256x8"
New-Item -ItemType Directory -Force build/m53, build/m53/ref, build/m53/cross-only | Out-Null
& $attn --cross | Set-Content -Encoding ascii build/m53/cross.jsonl
& $attn --windows build/piano-int8.safetensors build/m4 9 ref 256x1 256x8 |
    Set-Content -Encoding ascii build/m53/cross-windows.jsonl
& $attn --self | Set-Content -Encoding ascii build/m53/self.jsonl
foreach ($mode in "int8", "bf16") {
    $rounds = if ($mode -eq "int8") { 36 } else { 12 }
    & $attn --windows "build/piano-$mode.safetensors" build/m4 $rounds ref 256x8 $plan |
        Set-Content -Encoding ascii "build/m53/$mode-windows.jsonl"
    if ($LASTEXITCODE) { throw "Timing failed" }
}
python benchmarks/native/summarize_attention.py build/m53/cross.jsonl build/m53/cross-windows.jsonl `
    build/m53/self.jsonl build/m53/int8-windows.jsonl build/m53/bf16-windows.jsonl |
    Set-Content -Encoding ascii build/m53/timing.jsonl
~~~

Collect raw outputs and matched histories separately. The silence fixture intentionally returns status 3. The comparison against upstream returns status 2 for the documented token differences.

~~~powershell
$clips = (Get-ChildItem build/m4-validation -Filter *.safetensors).FullName
foreach ($mode in "int8", "bf16") {
    $model = "build/piano-$mode.safetensors"
    $fixed = (Get-ChildItem build/m4 -Filter "$mode-*.safetensors").FullName
    $probes = (Get-ChildItem build/m4-probes -Filter "$mode-*.safetensors").FullName
    & $decoder --attention ref --generate $model @clips |
        Set-Content -Encoding ascii "build/m53/ref/$mode.jsonl"
    & $decoder --attention 256x8 --generate $model @clips |
        Set-Content -Encoding ascii "build/m53/cross-only/$mode.jsonl"
    & $decoder --attention $plan --generate $model @clips |
        Set-Content -Encoding ascii "build/m53/$mode.jsonl"
    & $decoder --attention ref --generate $model @fixed |
        Set-Content -Encoding ascii "build/m53/$mode-ref-fixed.jsonl"
    & $decoder --attention $plan --generate $model @fixed |
        Set-Content -Encoding ascii "build/m53/$mode-candidate-fixed.jsonl"
    & $decoder --attention $plan --verify $model build/m4 |
        Set-Content -Encoding ascii "build/m53/$mode-verify.jsonl"
    if ($LASTEXITCODE) { throw "Regression failure" }
    & $decoder --attention $plan --compare $model @probes |
        Set-Content -Encoding ascii "build/m53/$mode-probes.jsonl"
    & $attn --audit $model $plan @fixed @clips |
        Set-Content -Encoding ascii "build/m53/$mode-audit.jsonl"
    if ($LASTEXITCODE) { throw "Audit failed" }
}
~~~

In WSL, run from the repository root. Keep the original M4 scores and token files intact.

~~~bash
source ~/aria-bench1/bin/activate
PYTHONPATH=tests/reference python - <<'PY'
from pathlib import Path
import decoder_validation as v
v.check_sources()
for folder in ["build/m53", "build/m53/cross-only"]:
    v.OUT = Path(folder)
    v.score()
PY
python benchmarks/native/check_attention.py build/m53 > build/m53/parity.jsonl
~~~

The checked-in audit concatenates the two audit reports, INT8 first. Compare `timing.jsonl` and `parity.jsonl` with the linked summaries. Exact timings will vary with clocks and power settings.
