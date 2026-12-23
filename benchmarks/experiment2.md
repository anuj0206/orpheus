# Experiment 2 · How much future audio helps Aria?

This first screen uses two five-second excerpts from [MAESTRO v3](https://magenta.tensorflow.org/datasets/maestro), selected by MIDI density before inference. Validation CSV rows 476 and 566 (zero-based) are Schubert/Liszt's Der Mueller und der Bach and Chopin's Étude Op. 10 No. 5. The first ten seconds supply real history. The next five seconds contain 11 and 109 labeled note attacks respectively. No local Aria fixture was used as ground truth.

## Pilot results

| Extra audio | Schubert/Liszt onset F1 | Chopin onset F1 |
| --- | ---: | ---: |
| 0 ms | 77.8% | 95.3% |
| 50 ms | 90.0% | 97.7% |
| 100 ms | 85.7% | 99.1% |
| 250 ms | 90.0% | 98.6% |
| 500 ms | 85.7% | 99.1% |
| 1000 ms | 95.7% | 99.1% |
| 2000 ms | 95.7% | 99.1% |
| Full audio, fixed prompt | 100% | 99.1% |
| Full audio, BOS only | 100% | 99.1% |

At 100 ms Chopin had 107 matches and two misses. The sparse excerpt had nine matches, two misses and an extra A4 near 13.23 seconds. Even at one second the extra A4 remained. None of the 138 distinct cutoff runs reached the generation cap.

One second was the shortest tested delay within five F1 points of full audio on both excerpts. With only 11 labels on the sparse side a single error moves the result substantially. Keep shorter delays in the larger study. Next use 12 ten-second intervals from at least six validation performances, vary bin alignment and refine the short-delay settings with 50 ms bins. Evaluate note releases, pedal events and continuous replay separately.

## Method

1. Decode only the first ten seconds to get a fixed prompt. Stop before an event at or beyond ten seconds. Remove EOS. Use no MIDI labels for generation.
2. For each 250 ms interval ending at t, reveal the recording through t plus the requested delay. Cut before resampling, then right-pad to 30 seconds. Run the compiled BF16 decoder from Experiment 1 with a fresh prefill. Stop at EOS, a timestamp at or beyond the earlier of cutoff and 15 s, or 800 generated steps. Apply the same rule with a 1600-step cap when deriving history. Keep partial predictions and flag capped bins. Reuse identical cutoffs within a piece.
3. Take only complete note-on triples in each half-open interval. Join bins before matching. Match one-to-one by identical pitch within 50 ms, maximizing the number matched and then minimizing total absolute time error. Duplicates count as false positives. Report timing and velocity errors only on matches.
4. Compare to the same prompt with all 30 seconds of audio and to upstream process_segments with a BOS-only prompt on all 30 seconds. Both controls score the identical five seconds. No file-level silence cleanup, revision policy or stitching across 30-second windows is applied.

The delay column measures **extra audio after a bin ends**. Individual notes already wait between zero and 250 ms for the bin to close. Inference, queues and presentation add further delay. The pilot does not simulate a live clock or measure microphone latency.

## Reproduce

From the repository root use the WSL environment and pinned checkout from [Experiment 1](experiment1.md). The fetch step downloads the MIDI archive and selected ranges from the full audio ZIP. Source excerpts and per-cutoff predictions stay under build/pilot2. The committed [score summary](pilot2.json) includes source paths and hashes.

~~~bash
source ~/aria-bench1/bin/activate
python benchmarks/fetch2.py
python benchmarks/test_score2.py
python benchmarks/pilot2.py
python benchmarks/score2.py
~~~

The tests compare 300 small randomized assignments to exhaustive search and check interval boundaries, duplicates, cap accounting and the inclusive 50 ms threshold.
