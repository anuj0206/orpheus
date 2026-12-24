# M5.4 · Numerical consistency in single-token decoding

**Enable ordered attention on the RTX 4050 Laptop GPU with Full C2 and single-token replay.** The revised kernel preserved the original native scores and tokens across all 30 cases. The CPU selection check now agrees with CUDA on every tested row. One velocity decision on identical input still differs from upstream Aria.

[Attention results](m54-attention.jsonl) · [Selection results](m54-selection.jsonl) · [CUDA implementation](../../src/cuda/kernels/attention.cu) · [Dispatch and overrides](../../docs/decoder.md#single-token-attention)

## What changed the tokens

The [M5.3 split kernels](m53-attention.md) changed how FP32 terms were added. Rounding each partial sum can change a value just enough to round to a different BF16 number. Later decoder layers can amplify that difference. We varied one operation at a time against the new ordered kernel. Each variant used the same launch shapes, the same native token history and the same BF16 inputs at the isolated attention calls.

| Operation varied | Changed BF16 elements in 36,864 | Changed INT8 choices in 2,119 | Changed BF16 choices in 2,121 |
| --- | ---: | ---: | ---: |
| Preserve all three orders | 0 | 0 | 0 |
| Pair adjacent query and key channels for each dot product | 3 | 10 | 13 |
| Use warp sums for the softmax denominator | 0 | 10 | 17 |
| Sum values in eight interleaved groups instead of four | 6 | 12 | 16 |

The isolated test used 48 saved model calls. The choice test applied the perturbation to cross-attention and self-attention buckets from 256 up. It used the long fixture and recordings 1159 and 534 per precision. Each row is a separate experiment. The counts overlap and cannot be summed. The older split kernel changed four isolated values and also merged independently normalized partials. These experiments show three sufficient causes of drift without assigning every M5.3 difference to one operation. A small isolated check alone missed the denominator issue.

### Keep the arithmetic stable

1. Use eight blocks of 256 threads per head to compute independent query-key scores. Keep the original pairing of channel `i` with `i + 32` and the original warp reduction.
2. Store one FP32 score per head and visible position. Finish each head in one block using the native peak, exponential, sum tree, four interleaved value sums per channel and final BF16 rounding. Unroll the value loop to overlap independent loads. No partial softmax merge is needed.
3. Reuse a single aligned scratch range across all heads, layers and decode steps. The largest shape needs 12 × 4,096 FP32 scores. The decoder workspace grows from 175,012,570 to 175,209,180 bytes, including two alignment bytes. Prefill stays unchanged, including a one-token prompt.

The operation sweep alternates reference and ordered launches for 12 rounds. Each sample averages four graph replays across six layer caches. Both launches count toward ordered time. All outputs had to match byte for byte before timing. The medians guide the [bucket selection](../../src/inference/decoder.cpp) before graph capture.

| Operation | Positions sampled | Reference µs | Ordered µs | Selected |
| --- | --- | ---: | ---: | --- |
| Cross | 1,500 | 90.92 | 40.36 | Ordered |
| Self, 128 | 1 / 32 / 64 / 128 | 3.18 / 3.75 / 4.95 / 7.42 | 4.25 / 4.22 / 4.48 / 6.04 | Reference |
| Self, 256 | 129 / 192 / 256 | 7.59 / 9.49 / 11.43 | 6.10 / 6.72 / 7.38 | Ordered |
| Self, 512 | 439 | 17.07 | 9.88 | Ordered |
| Self, 1,024 | 937 | 35.11 | 17.34 | Ordered |
| Self, 2,048 | 1,500 | 85.80 | 37.76 | Ordered |
| Self, 4,096 | 3,072 | 151.25 | 63.98 | Ordered |

The first bucket has mixed results. Keeping the reference protects the shortest histories and avoids another graph boundary. Ordered won at every sampled length above 128. The full table covers 20 self-attention lengths. Only the short and long fixtures have integrated latency measurements. All unvalidated devices and graph modes keep the reference unless explicitly overridden.

## Window performance

Windows x64 Release, native CUDA 13.4 build, batch one, saved encoder features, resident model, warmed full C2, one graph replay per step, poll four and repetition guard enabled. Each round rotates the control, ordered cross-attention alone and the final plan. Measurements include cross KV preparation, prefill, decode and result transfers. They exclude model loading, graph setup, the audio encoder, microphone capture and live display.

| Model and fixture | Reference median ms | Cross only ms | Final median ms | Reference → final p95 ms | Median reduction |
| --- | ---: | ---: | ---: | ---: | ---: |
| INT8 short | 93.44 | 71.71 | 71.75 | 95.87 → 73.65 | 23.2% |
| INT8 long | 639.17 | 515.68 | 461.91 | 642.78 → 464.68 | 27.7% |
| BF16 short | 115.81 | 92.02 | 92.81 | 119.65 → 95.48 | 19.9% |
| BF16 long | 752.15 | 628.93 | 572.63 | 756.50 → 576.93 | 23.9% |

The final plan won every paired full-window trial (36 per INT8 window, 12 per BF16 window). The nearest-rank p95 improved in each case. Short used 85 choices and long used 499. All configurations agreed on output, counts, stops, polls, scheduled work and bucket launches, including separate 64-choice controls. The short fixture never leaves the first bucket, so its cross-only and final plans perform the same work. These results meet the agreed [Q8 timing rule](../../docs/single-token-attention.md#q8--timing-and-adoption).

## Correctness scope

- The original and revised kernels produced identical raw logit values for all 9,803 INT8 and 9,800 BF16 choices, covering 67,022,657 scores. Each model used short, long, guarded silence and the twelve labeled windows. Free generation also matched, including stop reasons and trimmed boundaries.
- The 24 labeled outputs from the automatically selected plan reproduced the saved M5.3 native reference files byte for byte. The three lost sustained-ending matches per precision in the earlier experiment therefore disappear. The five [M5.0 comparisons against upstream](m5-parity.md) were also unchanged. Their existing discrepancies remain open.
- The Release suite checks 32 self-attention lengths from 1 through 4,096 against FP64, saved attention inputs, forced histories, graph boundaries, cache rewinds, inactive positions and live previews. Compute Sanitizer reported no errors for memory, initialization and synchronization on the attention test. Race checking was limited to 20 ordered finish launches.
- Exactness here is an observation on this device, build and sample. Keep future comparisons against `--attention ref` explicit, since omitting the plan now enables dispatch.

## Why the selectors disagreed

In INT8 recording 87, step 518 (zero-based), IDs 403 and 404 tied at 20.75. These represent velocities 55 and 60. Aria adjusts the winner using a weighted average over nearby IDs. That average ended up a fraction of a token below the midpoint. With FP32 rounding it can land exactly on 403.5, which rounds to the even ID 404.

We saved the 3,419 raw BF16 scores for each decision. Replaying CUDA selection in isolation reproduced the generated transcript. The following experiment changed two operations in the host calculation independently, holding the inputs, exponential, pedal bias, mask, epsilon and final rounding fixed.

| FP32 sum order | Weighted sum | Mean at 87/518 | Different from CUDA in 19,603 model rows | Different in 4,096 stress rows |
| --- | --- | ---: | ---: | ---: |
| Serial | Separate multiply and add (old CPU) | 403.5 | 1 | 858 |
| Serial | Fused multiply-add | 403.5 | 1 | 627 |
| CUDA tree | Separate multiply and add | 403.5 | 1 | 564 |
| CUDA tree | Fused multiply-add (new CPU) | 403.49996948 | 0 | 0 |

The sum of all softmax weights shifted from 2.02520943 to 2.02521038. The [CPU check](../../src/inference/policy.cpp) now mirrors the 256 strided sums and pairwise reduction in [CUDA](../../src/cuda/kernels/select.cu). Both explicitly fuse multiplication and addition for the weighted IDs. GPU decisions and score buffers matched their pre-fix files byte for byte. There is no new host readback or tie-breaking heuristic. The policy test covers three small equal-peak examples. Host and device exponential functions can still round differently on other inputs or platforms.

### Independent checks

The [pinned Aria selector](../../tests/reference/selection.py) ran on the **same saved native scores** with batch one and BF16 autocast. It chose 404 on 87/518, agreeing with the old CPU by coincidence. This was its only difference from native CUDA on the 19,603 model rows. We kept the existing production result. Replacing it would change a checked native token, which requires review under [Q7](../../docs/single-token-attention.md). This check isolates selection and says nothing about how often the two models produce the same logits.

- FP64 gave 403.49998709 for 87/518, agreeing with the native choice. FP64 also had one difference of its own on BF16 recording 793 at step 510, where native and Aria both took 404. Higher precision alone cannot reproduce every rounded implementation.
- A control forced the unmodified prefix through step 518 and reproduced the free run. Forcing 404 instead and resuming greedy decoding changed the velocity of pitch 51 at 11.84 s by +5. Slots 773, 775 and 777 reordered three endings at 17.48 s. The same pitches ended at the same time. All other returned IDs matched. Both runs stopped at the same boundary after 897 choices with 895 complete IDs.
- The synthetic stress rows deliberately put equal peaks at adjacent IDs with tiny random tails. Aria differed from native on 1,916 of 4,096 such rows. This measures sensitivity around rounding boundaries. It cannot estimate a failure rate for recordings.

[Selection counts and examples](m54-selection.jsonl) · [Native experiment](selection.cpp) · [Validation script](check_numerics.py)

## Reproduce the attention tests

Start in the [Windows developer environment](../../docs/development.md) with the M4 fixtures, the twelve M4 validation inputs and the prepared models. Use the same binary and GPU for all plans. Run timing separately from tests, profilers and other GPU work.

~~~powershell
cmake --build --preset release
$attn = ".\build\native\release\orpheus-attention.exe"
$decoder = ".\build\native\release\orpheus-decoder.exe"
New-Item -ItemType Directory -Force build/m54 | Out-Null
& .\build\native\release\test_attention.exe build/m4-attention.safetensors |
    Set-Content -Encoding ascii build/m54/isolated.txt
& $attn --ordered | Set-Content -Encoding ascii build/m54/ops.jsonl
if ($LASTEXITCODE) { throw "operation sweep failed" }
foreach ($case in 'paired-dot','warp-mass','eight-stripes') {
 $spec = "$case,ref,$case,$case,$case,$case,$case"
 foreach($mode in 'int8','bf16'){
  & $attn --audit "build/piano-$mode.safetensors" $spec "build/m4/$mode-long-1.safetensors" "build/m4-validation/1159.safetensors" "build/m4-validation/534.safetensors" | Set-Content -Encoding ascii "build/m54/$case-$mode.jsonl"
  if($LASTEXITCODE){throw "failed $case $mode"}
 }
}
$clips = (Get-ChildItem build/m4-validation -Filter *.safetensors).FullName
foreach($mode in 'int8','bf16') {
  $fixed = (Get-ChildItem build/m4 -Filter "$mode-*.safetensors").FullName
  & $attn --audit "build/piano-$mode.safetensors" "ordered,ref,ordered,ordered,ordered,ordered,ordered" @fixed @clips | Set-Content -Encoding ascii "build/m54/$mode-audit.jsonl"
  if($LASTEXITCODE){throw "audit failed for $mode"}
}
foreach($mode in 'int8','bf16'){
  $rounds = if($mode -eq 'int8'){36}else{12}
  & $attn --windows "build/piano-$mode.safetensors" build/m4 $rounds ref ordered "ordered,ref,ordered,ordered,ordered,ordered,ordered" | Set-Content -Encoding ascii "build/m54/$mode-windows.jsonl"
  if($LASTEXITCODE){throw "timing failed $mode"}
}
python benchmarks/native/check_numerics.py build/m54 | Set-Content -Encoding ascii build/m54/report.jsonl
~~~

The experiment uses the M5.3 [matched-history audit](m53-attention.md#where-choices-diverged) with the original native path pinned as its control. A zero maximum absolute logit error covers every score in the replay. When no choice diverges, the audit also verifies the full free token sequence, count, final ID, complete prefix and stop. This compares native versions. The separate M5.0 upstream discrepancies remain open.

### Frozen output and upstream controls

Use the M5.3 [reference outputs](m53-attention.md#reproduce) and the five M5.0 probe fixtures. The saved comparison reports contain raw tokens and stay local. The expected status 2 indicates the existing upstream differences. Compare the full JSON output for the two plans.

~~~powershell
$clips = (Get-ChildItem build/m4-validation -Filter *.safetensors).FullName
foreach($mode in 'int8','bf16') {
  $model = "build/piano-$mode.safetensors"
  $probes = (Get-ChildItem build/m4-probes -Filter "$mode-*.safetensors").FullName
  & $decoder --fused-selection --generate $model @clips | Set-Content -Encoding ascii "build/m54/$mode-default.jsonl"
  if($LASTEXITCODE){throw "generation failed $mode"}
  & $decoder --fused-selection --attention ref --compare $model @probes | Set-Content -Encoding ascii "build/m54/$mode-probes-ref.jsonl"
  if($LASTEXITCODE -ne 2){throw "expected upstream differences $mode"}
  & $decoder --fused-selection --attention "ordered,ref,ordered,ordered,ordered,ordered,ordered" --compare $model @probes | Set-Content -Encoding ascii "build/m54/$mode-probes-ordered.jsonl"
  if($LASTEXITCODE -ne 2){throw "expected upstream differences $mode"}
  foreach($pair in @(
      @("build/m53/ref/$mode.jsonl","build/m54/$mode-default.jsonl"),
      @("build/m54/$mode-probes-ref.jsonl","build/m54/$mode-probes-ordered.jsonl")
  )){
    if ((Get-FileHash $pair[0]).Hash -ne (Get-FileHash $pair[1]).Hash){throw "Changed comparison $pair"}
    Write-Output "Identical files $pair"
  }
}
~~~

## Reproduce selector isolation

Run on Windows with the same native fixtures. Pin the fused selector to reproduce the measurements taken before the [M5.6 default change](m56-numerics.md). The probe also recomputes the previous serial CPU formula on every saved row. The four numbers in `misses` and `means` follow the table order above. Binary dumps are little-endian arrays under `build`, one row of 3,419 BF16 scores and one 32-bit CUDA choice per step.

~~~powershell
$sel='build/native/release/orpheus-selection.exe'
New-Item -ItemType Directory -Force build/m54/after | Out-Null
$clips=(Get-ChildItem build/m4-validation -Filter *.safetensors).FullName
foreach($mode in 'int8','bf16'){
 $fixed=(Get-ChildItem build/m4 -Filter "$mode-*.safetensors").FullName
 & $sel --fused-selection "build/piano-$mode.safetensors" build/m54/after @fixed @clips | Set-Content -Encoding ascii "build/m54/$mode-after.jsonl"
 if($LASTEXITCODE){throw 'selection probe failed'}
}
& $sel --fused-selection --stress build/m54/after | Set-Content -Encoding ascii "build/m54/ties-after.jsonl"
if($LASTEXITCODE){throw 'ties test failed'}
& $sel --fused-selection --branch build/piano-int8.safetensors build/m4-validation/87.safetensors 518 404 |
    Set-Content -Encoding ascii build/m54/branch.jsonl
~~~

In the pinned [WSL reference environment](../../docs/decoder.md#reproduce-reference-checks), replay the saved rows, then run the combined selection checks. Run both validators with Python assertions enabled.

~~~bash
python tests/reference/selection.py build/m54/after > build/m54/upstream.jsonl
python benchmarks/native/check_numerics.py build/m54 --selection
~~~
