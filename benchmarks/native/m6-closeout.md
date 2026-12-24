# M6 final numerical review

**Keep the M6 defaults.** All 24 native outputs reproduced the [original single-window results](m6.md). None of the three candidate changes consistently preserved attacks, sustained endings and pedal matches. The review is complete. Exact Aria parity remains unresolved, and the window interface remains experimental. Use this baseline to separate subsequent file-stitching errors from existing single-window differences.

[Measurements for all controls and 52 replay interventions](m6-closeout.jsonl) | [Encoder checks](encoder_review.cpp) | [Scoring and verification](../../tests/reference/m6_closeout.py)

All 23 Windows Release CTest cases passed after the diagnostic changes. Compute Sanitizer memcheck reported zero errors on `test_attention`, including the new encoder rounding test. The convolution and attention performance work remains deferred.

## Why the outputs diverge

We used the same 12 local validation recordings, paired INT8 and BF16 decoder traces, and 50 ms event tolerance as the original M6 evaluation. The two precision modes share the same audio encoder. Each RMSE below is the mean of the 12 per-window RMSE values.

1. **The frontend matched.** All 18,432,000 normalized mel values matched the pinned PyTorch reference exactly. After convolution, GELU and position addition, 7,986 of 13,824,000 BF16 values differed (0.058%). Mean RMSE there was 0.000217.
2. **Early rounding propagates.** We substituted just the native positional sum into the six original PyTorch blocks. The control with Aria's own positional sum reproduced every reference embedding exactly. With the substitution, mean RMSE grew to 0.002699 after the first block and reached 0.009702 after final normalization. Full native RMSE was 0.009740. A perturbation before attention is sufficient to produce errors of this scale. These are separate runs, so their ratio cannot be interpreted as a fraction of error attributable to convolution.
3. **The attention arithmetic also matters.** We supplied exactly the same first-block queries, keys and values to both implementations. Native FP32 attention differed from Aria at 10.19% of BF16 output elements. Rounding the softmax numerator to BF16 at the running maximum of reverse-order 128-key tiles brought that to 0.26%. This diagnostic approximates the reference arithmetic. It keeps the denominator in FP32. Isolated RMSE fell from 0.000467 to 0.000098, while full embedding RMSE only fell from 0.009740 to 0.009651.
4. **Small changes can alter later events.** On three recordings, we forced the native decoder through each divergent Aria choice in order, then let it finish freely. Every intervention verified the identical prefix, the original choice and the replacement. The final run in each series exactly reproduced the Aria tokens. The result of each change depends on all earlier forced choices.

## Which choices changed pedal matches

Steps start at zero. The raw score margins and choice types are in the evidence file. A timestamp bin is 10 ms and a velocity bin is five MIDI velocity units. The selector can interpolate neighboring bins, so the top-two logit margin alone does not determine the final ID.

| Recording | INT8 | BF16 |
| --- | --- | --- |
| 534 | The only disagreement on Aria histories was a velocity one bin lower at step 101. The native top scores tied. Restoring this choice recovered the later pedal transition, moving it from 85 to 25 ms early. | Restoring that velocity temporarily lost a pedal match. Restoring a note ending at step 147 recovered it. The two original outputs had equal pedal match counts. |
| 1159 | Restoring a note ending in place of a pedal choice at step 126 recovered two matches. Steps 275, 283 and 442 alternately lost, recovered and lost two. Restoring a timestamp at 572 recovered two for good. This last disagreement also occurred with saved Aria embeddings. | Restoring a note ending at step 638 recovered two matches. Aria's two leading scores tied at that step. |
| 939 | Restoring a timestamp at step 100 removed the native path's one extra correct pedal match. | Same result. |

On 1159, each missed transition was one tick earlier than Aria predicted and about 5 ms outside the scoring tolerance. Recording 534 had a larger 60 ms displacement. A uniform timestamp correction would miss the changes in direction and the dependence on previous tokens.

## Trial results

Each row covers 12 free generations. The position-only control runs Aria's blocks after the native positional sum. The other controls run the native encoder. All use the same unmodified native decoder, a fresh prompt and the same labeled middle ten seconds per recording.

| Mode | Encoder | Onset F1 | Ending F1 | Pedal F1 | Velocity MAE | Exact Aria windows |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| INT8 | Current | 99.32% | 94.49% | 88.95% | 2.115 | 0 |
| INT8 | Reverse tiles | 99.27% | 94.59% | 90.00% | 2.124 | 1 |
| INT8 | Welford LayerNorm | 99.27% | 94.59% | 90.53% | 2.130 | 0 |
| INT8 | Both | 99.32% | 94.59% | 89.47% | 2.103 | 1 |
| INT8 | Position only | 99.32% | 94.54% | 90.00% | 2.110 | 0 |
| BF16 | Current | 99.42% | 94.78% | 89.47% | 2.111 | 0 |
| BF16 | Reverse tiles | 99.42% | 94.44% | 90.00% | 2.129 | 0 |
| BF16 | Welford LayerNorm | 99.42% | 94.74% | 90.53% | 2.126 | 0 |
| BF16 | Both | 99.32% | 94.44% | 89.47% | 2.109 | 0 |
| BF16 | Position only | 99.32% | 94.59% | 88.95% | 2.071 | 0 |

Welford gave the highest pedal score but introduced a false INT8 attack on 1274. Reverse tiles introduced a false INT8 attack on 1159. Combining both changes improved pooled INT8 scores while losing one sustained-ending match each on 534 and 87 and gaining three on 1274. In BF16 the combination lost a matched attack on 1161. All three trials changed native tokens. We kept them diagnostic-only. The sample includes the recordings used to identify the problem, so a gain here would still need independent validation.

## Reproduce

Start with [the M6 inputs and local results](m6.md#reproduce). Build the Release test targets. Use the pinned WSL environment to export the first-block inputs and verify the original reference embeddings.

```sh
python tests/reference/m6_isolate.py export
```

Run the native encoder checks in a Windows CUDA developer shell.

```powershell
$root = 'build/m6/review'
$ids = (Get-ChildItem "$root/*.safetensors").BaseName
& build/native/release/orpheus-encoder-review.exe build/piano-int8.safetensors build/m6 $root @ids |
    Set-Content -Encoding ascii "$root/stages.csv"
if ($LASTEXITCODE) { throw 'Encoder review failed' }
```

Use WSL to combine the new embeddings with the original prompts and forced traces, and run the position-only control.

```sh
python tests/reference/m6_isolate.py package
python tests/reference/m6_isolate.py propagate
```

In PowerShell, run the controls and the forced-prefix diagnostics. Exit 2 from `--diagnose` signals a token difference, which is expected for these inputs.

```powershell
$root = 'build/m6/review'
$exe = 'build/native/release/orpheus-decoder.exe'
foreach ($mode in 'int8','bf16') {
    $model = "build/piano-$mode.safetensors"
    foreach ($variant in 'native','reverse','welford','both','position') {
        $dir = "$root/$variant"
        if ($variant -ne 'position') { $dir = "$dir/$mode" }
        $files = (Get-ChildItem "$dir/*.safetensors").FullName
        & $exe --generate $model @files | Set-Content -Encoding ascii "$root/$variant/$mode-generate.jsonl"
        if ($LASTEXITCODE) { throw "Generation failed for $mode $variant" }
    }
    $probes = (Get-ChildItem "$root/native/$mode/*.safetensors" |
        Where-Object { $_.BaseName -in '534','939','1159' }).FullName
    & $exe --diagnose $model @probes | Set-Content -Encoding ascii "$root/native/$mode-diagnose.jsonl"
    if ($LASTEXITCODE -notin 0,2) { throw "Replay failed for $mode" }
}
```

Finally run `python tests/reference/m6_closeout.py` in WSL. Compare `build/m6/review/review.jsonl` with the committed measurements. The file includes counts in the same order as M6 and changes in label matches relative to the native baseline. Keep raw fixtures, model outputs and replay tokens under the ignored build directory.
