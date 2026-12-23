# Experiment 3 · How much future audio does Aria need?

**Start the next replay test with 100 ms of lookahead for note previews.** With updates every 50 ms this matched 1,003 of 1,035 attacks and produced 24 extra attacks. The two Schumann performances scored 96.7% and 96.5%. Test 150 ms alongside it for better consistency across pieces. Allow later revisions to releases and pedal changes.

## Results with 50 ms updates

The table shows pooled event F1. The last column counts recordings whose attack F1 was at most five percentage points below the stock full-audio control.

| Extra audio | Attacks | Sustained endings | Pedal changes | Within 5 points |
| ---: | ---: | ---: | ---: | ---: |
| 0 ms | 73.8% | 19.2% | 11.9% | 0/12 |
| 50 ms | 95.3% | 79.0% | 53.9% | 8/12 |
| 100 ms | 97.3% | 87.2% | 69.1% | 10/12 |
| 150 ms | 97.9% | 89.8% | 71.3% | 11/12 |
| 200 ms | 98.0% | 90.9% | 75.3% | 11/12 |
| 250 ms | 97.5% | 91.6% | 78.5% | 10/12 |
| 500 ms | 98.4% | 91.3% | 81.9% | 11/12 |
| 1 s | 98.6% | 92.5% | 85.6% | 11/12 |
| 2 s | 98.6% | 92.1% | 83.9% | 12/12 |
| Full, fixed prompt | 99.4% | 92.5% | 86.8% | 12/12 |
| Stock full audio | 99.3% | 94.6% | 90.5% | 12/12 |

The pooled onset target first passed at 50 ms, but all twelve pieces passed together only at 2 s. At 100 ms the sparse, medium and dense groups scored 96.6%, 96.5% and 97.8%. Two recordings fell outside the target, rows 1216 and 1274. The mean across pieces was 97.0%. Matched attacks had 4.1 ms mean timestamp error and 2.34 MIDI velocity units of mean absolute error. Timestamp error measures the estimated position of the attack, not when a listener would see it.

**Why update frequency matters.** Without extra audio, moving from 250 ms updates to 50 ms updates reduced attack F1 from 94.6% to 73.8%. The larger bins gave earlier notes more time to develop. At 100 ms lookahead, both 250 ms schedules scored well (98.5% and 97.9%), but a note can wait up to 350 ms for audio alone.

**Why delay finalization.** At zero extra audio, the decoder emitted 7,996 unmatched note endings across the joined bins. At 100 ms this fell to 152. Even stock predictions scored only 43.9% against physical key releases. A display of sustained sound and a reconstruction of exact finger releases are different objectives. The fixed history prompt also reduced full-audio pedal F1 from 90.5% to 86.8%, so more future context alone may not close the gap.

All 2,880 shortened prefixes completed without hitting the context limit. Five unit tests passed and an independent assignment solver verified all 1,392 event comparisons. This is a quality screen on 120 seconds of recorded music. The next step is to measure whether the engine can actually deliver updates on schedule while carrying its own state across windows.

## Design

We expanded [the pilot](experiment2.md) to twelve new [MAESTRO v3](https://magenta.tensorflow.org/datasets/maestro) validation recordings. Each contributes seconds 10 through 20, preceded by ten seconds of real piano audio. We selected four relatively sparse excerpts (33–40 attacks), four medium (44–86), and four dense (135–187) using MIDI counts before inference. These are separate recordings, including two performances of Schumann's Sonata No. 2. All come from 2017–2018 and all are opening passages. The sample is deliberately varied and small.

Each run begins with a fixed musical prompt generated from only the first ten seconds. The prompt can include mistakes. We then reveal audio through an update boundary plus the specified lookahead, trim before resampling and pad to 30 seconds. We score only events inside the update interval. With updates every 50 ms and 100 ms lookahead, a note waits roughly 100–150 ms for audio alone. The offline sweep does not measure compute, queueing or display delay.

- **Primary sweep.** Every 50 ms from 10.05 to 22 seconds yields 240 audio prefixes per performance. We reuse identical predictions across nine lookahead settings and three update schedules. One schedule uses 50 ms bins. The other two use 250 ms bins with boundaries shifted by zero or 100 ms and clipped at the scoring edges.
- **Controls.** Stock uses all 30 seconds of audio with only the start token, following upstream segment decoding. Full uses all 30 seconds and the same fixed prompt as the sweep. Differences between the two reflect prompt conditioning. Neither invokes file-level cleanup.
- **Execution.** We use the compiled BF16 decoder and pinned software from [Experiment 1](experiment1.md). We batch twelve independent inputs with the same prompt length, retain upstream token selection and stop before events at or beyond the available audio or second 20. EOS and the upstream context limit still apply. A copy of the full-context input in every lane checks consistency. This measures transcription quality under repeated decoding, not sustainable batch-one speed.
- **Scoring.** Join bins before one-to-one matching within 50 ms. Require the same pitch or pedal direction. Maximize matches, then minimize total absolute timing error. A duplicate costs a false positive. Velocity and timing errors use matched events only. Onset F1 is the primary metric. The pooled score weights each event equally, while mean piece F1 gives each passage equal weight. The five-point target is relative to stock in absolute F1 percentage points.
- **Note endings.** Aria's tokenizer calls `resolve_pedal`, which can extend notes until the pedal rises or the same pitch is struck again. We use the same function on the reference MIDI for note endings. We also compare the same predictions against physical key releases. Pedal changes use MIDI controller 64 crossing 64. These are separate event tests. They do not require an onset and offset to belong to the same matched note.

## A failure worth reproducing

On recording 939 with 50 ms updates and 250 ms lookahead, Aria matched all 44 attacks but produced 11 extras. In the 12.30 s prefix it emitted the same three pitches at the same three timestamps four times. In the 18.30 s prefix it repeated two pitches at 18.04 s. Both errors originated inside individual generations. They were not caused by counting an event in two bins. The same lookahead with 250 ms updates scored 98.9%, or 100% when those boundaries moved by 100 ms. The update schedule changes which generations contribute events.

We count exact repeated (pitch, timestamp) pairs beyond the first as duplicate attacks regardless of velocity. They stay in the raw score. A future event-merging experiment can test whether collapsing these improves reliability without suppressing legitimate repeated strikes.

## Reproduction

Use the repository root and the WSL environment from Experiment 1. Keep the Experiment 2 modules alongside these scripts. The fetcher reads selected byte ranges of the original archive. Audio, labels, prompts and cutoff traces stay in `build/experiment3`. The sweep checkpoints every twelve cutoffs. Use a new output directory when changing the model or protocol.

~~~bash
source ~/aria-bench1/bin/activate
python benchmarks/fetch3.py
python -m unittest discover -s benchmarks -p 'test_score*.py'
python benchmarks/run3.py
python benchmarks/score3.py
python benchmarks/verify3.py
~~~

The verifier independently selects events by their timestamps and uses SciPy's linear assignment solver to check match counts and timing errors. Raw counts, per-piece changes from each control and velocity errors are in [scores.csv](results3/scores.csv). See [summary.csv](results3/summary.csv) for grouped results and [sources.csv](results3/sources.csv) for IDs, durations of the source recordings and input hashes. In the CSVs, `off` means pedal-adjusted endings and `key` means physical releases.
