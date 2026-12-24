# M5.0 · Diagnosing musical differences

**Both M4 blockers remain open.** The checks here isolate decisions that change the music. They do not prove which floating-point operation first produced the difference. Keep the eager native implementation, strict comparison and paired MIDI scoring available throughout optimization.

[Intervention counts](m5-branches.csv) · [Reverse controls](m5-reverse.jsonl) · [M4 reference comparisons](m4.md#matched-midi-validation)

## What changed the transcription

| Case | Observation |
| --- | --- |
| INT8 1274 | With the original native history through step 697, eager Aria tied IDs 193 and 197 at step 698 and took 193 (pitch 60). Native favored 197 (pitch 64) by 0.0625. Both then agreed on the timestamp and velocity given the native choice. Native adds an unmatched attack at 18.31 s, velocity 45, and an ending at 18.35 s. |
| BF16 534 | With the reference history through 197, eager favored timestamp 2013 by 0.125. Native tied 2007 and 2013, taking 2007. On the native history **both** chose 2007. The pedal down at 15.89 s misses the 15.975 s label by 85 ms. Moving it to 15.95 s brings it within the 50 ms tolerance. |
| INT8 1159 | Correcting the 9.00 versus 9.01 s timestamp at step 427 restored the lost sustained ending match for pitch 58. Later corrections temporarily cost two pedal matches, both recovered at 572. |
| INT8 534 and BF16 939 | Correcting the one and three disagreements respectively left attack, sustained ending and pedal counts unchanged against eager. The deficits against the compiled baseline already occur in the eager reference. |

On 1274, correcting only the initial release order at step 161 did **not** remove the false attack. Extending the reference prefix through 304 removed it, through 356 brought it back, and through 536 removed it for all remaining tested prefixes. At 536 the top two IDs and their margins were identical, yet the weighted timestamp changed by 10 ms. A rule that only checks the argmax or the first disagreement would miss this. The fully corrected output also matched three fewer sustained endings than native.

On BF16 534, fixing the earlier velocity, release order and timestamp through step 194 still left the pedal miss. Fixing step 198 recovered it. The reverse control shows that earlier choices also affect the answer. A global tie-break change would be poorly justified.

## Method and gates

- Five M4 probes, 26 divergent choices. Force the complete reference path to locate disagreements on identical prefixes. Then force the prefix through each disagreement in turn and resume native greedy generation. Check the actual competing tokens, intervening prefix, stop and completeness. The last branch must equal the reference. This is a sequence of conditional comparisons, not 26 independent single-token edits to the original output.
- CSV `through` is the inclusive zero-based choice index, with -1 for free native generation. Margins are top-two scores before weighted ID adjustment. Errors cover all 3,419 raw logits at that step. Scoring uses the original hashed MAESTRO sources, seconds [10,20), a second assignment implementation and the archived M4 counts at both endpoints.
- For the reverse check, run eager upstream on the **native** prefix. At the first difference require all reference logits to reproduce exactly. The native step 698 on 1274 is a different history from the reference path at the same index.
- Maximum absolute error at the 26 disagreements was 0.21875. The largest error across **all** steps was 1.1328125 on INT8 1159 at step 939, ID 352 (2.453125 versus 1.3203125). Both selected ID 323. This exceeds the 0.75 maximum used for the three fixed M4 fixtures. Keep the outlier visible and the original fixture limits unchanged. Whole-probe logit RMSE ranged from 0.01208 to 0.01465.
- Compare future implementations with the frozen eager outputs as well as upstream. No tolerance for new missed or extra events has been approved. The targeted probes are too small and deliberately selected to estimate a population failure rate.

## Reproduce

Use the [M4 setup](../../docs/decoder.md) including validation and the five `build/m4-probes` traces. Run in the Windows CUDA developer shell from the repository root.

```powershell
New-Item -ItemType Directory -Force build/m5 | Out-Null
foreach ($mode in 'int8','bf16') {
    $files = (Get-ChildItem "build/m4-probes/$mode-*.safetensors").FullName
    & build/native/release/orpheus-decoder.exe --diagnose "build/piano-$mode.safetensors" @files |
        Set-Content "build/m5/$mode.jsonl" -Encoding ascii
    if ($LASTEXITCODE -ne 2) { throw "Expected the documented differences for $mode" }
}
```

Run in the pinned WSL reference environment.

```bash
python tests/reference/decoder_branches.py
python tests/reference/decoder_reverse.py
```

Compare `build/m5/branches.csv` and `build/m5/reverse.jsonl` to the linked results. Full token sequences and diagnostics stay local. The diagnostic mode accepts complete music probes with visible, untrimmed forks. It returns 2 for differences, 0 for exact parity and 1 on validation or execution failure.
