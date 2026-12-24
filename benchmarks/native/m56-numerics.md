# M5.6 · Numerical review

**Aria selection is now the default for INT8 and BF16.** It matched every checked Aria decision on identical inputs. It changes one native velocity and the order of three later note endings. The experimental changes to the model math recover the original note and pedal cases, but trade away other sustained-ending matches. The [performance numbers](m56.md) were collected with the previous fused selector.

[Selection checks](m56-selection.jsonl) · [Five-probe experiments](m56-ablations.jsonl) · [All paired scores](m56-parity.jsonl) · [Original failure analysis](m5-parity.md)

## Selection on identical scores

The initial rerun reproduced the five historical comparisons byte for byte. Changing only the weighted products from fused to separately rounded FP32 fixed INT8 recording 87, but failed two other checks on the expanded set of upstream scores and 1,832 of 4,096 synthetic ties. Those failures motivated the full experiment.

On BF16 793 the two timestamps at steps 624 and 924 fell on opposite sides of the desired rounding decision. For step 624 the warmed TorchScript function returned 1573 on a weighted mean of exactly 1572.5. Its first invocation on that row returned 1572. The target here is the **warmed** function in the pinned environment. Its behavior on exact halves is observable and may change with a different runtime.

Three changes reproduce it on the recorded inputs. Sum exponentials in 1,024 logical lanes and reduce within 32-lane groups before combining those groups. Round each FP32 weighted product before adding. Reduce the retained probabilities and products in aligned groups of four, then round the resulting nonnegative mean halfway up. CUDA uses four passes of 256 physical threads. CPU mirrors the same operations. The pedal bias, argmax order, allowed neighbors and termination rules are unchanged.

| Identical input rows | Count | Fused differences from Aria | Current selector differences |
| --- | ---: | ---: | ---: |
| Saved native logits | 19,603 | 1 | 0 |
| Eager Aria validation logits | 18,364 | 2 | 0 |
| Synthetic ties | 4,096 | 1,916 | 0 |

All 42,063 CPU and GPU decisions also agreed with each other under the new policy. The rows include related inputs and synthetic stress cases. Use a separate validation set to estimate the error rate. The decoder applies the same rules across recordings.

With `--aria-selection` alone, 23 of 24 validation outputs were unchanged. On INT8 87, ID 403 became 404 at step 518, moving velocity from 55 to 60. Three same-time endings changed order at 773, 775 and 777. The recording's velocity mean absolute error fell from 2.686 to 2.674. Attack, sustained-ending and pedal match counts were identical on every recording. These changes were approved under [Q7](../../docs/single-token-attention.md). Use `--fused-selection` to reproduce the previous behavior. In the saved selection JSON, `default_vs_aria` refers to the original fused path and `candidate_vs_aria` to the current default.

## Selector timing

A quick paired check on the RTX 4050 Laptop GPU with the Release library at `b7f3edb` found a small cost for the Aria selector. The [token changes above](#selection-on-identical-scores) were reviewed separately.

| Median | Fused | Aria |
| --- | ---: | ---: |
| Time per decision in an isolated graph | 3.31 ?s | 3.68 ?s |
| INT8 short window, 85 choices | 71.12 ms | 71.04 ms |
| INT8 long window, 499 choices | 459.14 ms | 460.04 ms |

The isolated test used the 499 saved INT8 long-window score rows. Each graph runs the selector once per row with independent one-choice states. Reset state before timing, use CUDA events around the graph and verify every choice afterward. Across 48 alternating pairs after eight warmup pairs, the Aria selector took a median 0.37 ?s more per choice. That projects to about 0.03 ms on the short window and 0.18 ms on the long one.

For full decoder calls, two decoders shared the INT8 model and differed only in `DecoderOptions::selection`. Both used all six C2 graphs, default attention and poll four. Alternate order for 12 pairs per window after two warmup pairs. Tokens, stop, scheduled steps and replay counts matched. The Aria path finished first in 7/12 short and 6/12 long pairs. The small median differences are within the run-to-run variation. This spot check used a temporary harness and did not measure live audio latency.

## Differences in the model scores

Run the decoder twice per comparison. First supply the upstream history and compare all 3,419 logits and the resulting choice at each step. Then let the decoder pick its own tokens and compare the music. The selector check on the saved reference logits must pass before either comparison starts. Across all 12 recordings in both precisions the expanded reference contains 18,364 choices. The first five fixtures regenerated identically. All labels use the M4 hashed sources, matching interval and independent assignment check.

The five original probes were used to explore the math of single-query attention and LayerNorm. The [ablation file](m56-ablations.jsonl) holds the original selector fixed and lists the flags for each run. The initial change to prefill alone reduced the 26 forced disagreements to 22 but increased the number of extra events from two to three. Changing the reduction in LayerNorm alone also yielded 22 and introduced missing events. Lower error in an isolated operation did not guarantee better music.

- `--welford` computes FP32 LayerNorm statistics from groups of four adjacent values with a parallel Welford reduction.
- `--tile-prefill` tests an approximation to the observed prefill rounding on a one-token prompt. Process the 1,500 cross-attention positions in three pairs of 256-key tiles, right tile first. Round exponential weights at each running maximum to BF16 for the numerator. Keep the denominator in FP32.
- `--scaled` applies the square root of the attention scale to Q and K separately. `--normalized` divides probabilities by their total before the value product. `--scaled-normalized` combines them. These single-query probes use the reference launch layout and exclude explicit attention-plan overrides. They affect self-attention steps and single-query cross-attention unless the tiled prefill takes precedence.

The candidate uses the new selector and Welford in both modes. INT8 adds tiled prefill and scaled, normalized attention. BF16 adds scaled attention. These were chosen on the five problem probes and tested across all 24 cases. There is no automatic dispatch to these paths. The validation set is small and includes the cases used to choose the flags.

| Matched history | Different choices | Largest absolute logit error | Exact windows | Extra / missing events in free generation |
| --- | ---: | ---: | ---: | ---: |
| INT8 selector only | 55 / 9,182 | 1.133 | 0 / 12 | 2 / 0 |
| INT8 candidate | 54 / 9,182 | 0.453 | 1 / 12 | 0 / 0 |
| BF16 selector only | 75 / 9,182 | 0.799 | 0 / 12 | 1 / 0 |
| BF16 candidate | 58 / 9,182 | 0.656 | 2 / 12 | 0 / 0 |

Exact requires matching forced decisions and free tokens through the stop. Extra and missing events compare counts by pitch and event kind, so they can hide timing and velocity differences. The 0.75 maximum from the fixed regression cases was exceeded on INT8 1159 and BF16 1161 with the selector alone. Both candidate maxima fell below it. Fixed short, long and silence checks passed their existing regression bounds for both variants in both precisions. Exact parity still fails on some fixed traces.

## Musical impact

| Model and path | Matched attacks | False attacks | Matched sustained endings | Matched pedal events |
| --- | ---: | ---: | ---: | ---: |
| INT8 native or selector only | 1,023 | 3 | 971 | 171 |
| INT8 candidate | 1,023 | 2 | 970 | 171 |
| INT8 eager Aria | 1,023 | 2 | 968 | 171 |
| BF16 native or selector only | 1,023 | 2 | 972 | 171 |
| BF16 candidate | 1,023 | 2 | 965 | 171 |
| BF16 eager Aria | 1,023 | 2 | 970 | 171 |

- **INT8 1274** lost the extra pitch-64 attack at 18.31 s and its ending. Sustained-ending matches went from 77 to 76. Eager Aria matched 74.
- **INT8 1159** recovered the sustained ending and reduced the maximum logit error from 1.133 to 0.219. INT8 827 lost one ending, reaching Aria's 44.
- **BF16 534** reproduced the entire eager sequence and moved pedal down from 15.89 to 15.95 s, within 25 ms of the label. Like eager, it matched one fewer ending than native. BF16 827 lost one pedal match, also matching eager's count. The total of 171 hides this swap.
- **Other BF16 losses** include three endings on 1274, two on 1159 and one on 827. Across those three cases the candidate matched five fewer endings than eager. These losses rule out promotion.

The candidate changed native tokens on 23 windows. Investigate the remaining matched-history differences and test on additional recordings before revisiting dispatch. No fixed thresholds were relaxed. Each event triple in the JSON is ordered as true positives, false positives and false negatives. The reference is eager Aria in the pinned setup. The compiled Experiment 6 comparison remains separate.

## Regression checks

All 19 Release tests passed. After the final test-only change the policy test passed again. Before the selector change, the fused graph path reproduced all 24 original native validation outputs byte for byte. Compute Sanitizer memcheck reported zero errors for the attention and operations tests and for the new selector on the 23,699 saved native and synthetic rows.

An additional memcheck on the entire policy test intermittently reported an invalid four-byte read in the conditional WHILE guard. The reported address was the base of the live four-byte counter. This was in the optional loop test, outside the selector. With allocation after earlier selection kernels, three of six repeated processes reported it. Initializing the allocation alone failed to eliminate the report. Allocating the counter with the other graph state before the first kernel, as the decoder does, passed six of six. The final test also writes a stale counter before **every** launch to verify the loop resets it, and passed eight of eight memcheck processes. The underlying cause of the allocation-order sensitivity is unresolved. Keep the loop experimental. The runtime and default single-step replay were unchanged by this test adjustment.

## Reproduce

Use the [M4 setup](../../docs/decoder.md) including saved validation inputs and native outputs. Generate the [M5.4 selection traces](m54-numerics.md#reproduce-selector-isolation) with `--fused-selection`, including the synthetic ties. Keep raw scores and generated tokens under the ignored build directory.

In the pinned WSL environment run

```sh
python tests/reference/decoder.py --all-validation --out build/m56/all
```

In a Windows CUDA developer shell run

```powershell
$decoder = "build/native/release/orpheus-decoder.exe"
build/native/release/orpheus-selection.exe --replay-aria build/m54/after build/m56/aria
python benchmarks/native/run_numerics.py $decoder build/m56
python benchmarks/native/run_numerics.py $decoder build/m56 --fixed
```

The runner checks graph output against eager generation for each variant. It accepts the documented comparison exit code 2 for unresolved differences. To repeat an ablation, place its flags before `--compare` on the five M5.0 fixtures with the corresponding model. Specify `--fused-selection` for these original five-probe controls.

Back in WSL run

```sh
python tests/reference/selection.py build/m54/after
python tests/reference/selection.py build/m56/aria
python tests/reference/decoder_parity.py build/m56
```
