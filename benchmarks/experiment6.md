# Experiment 6 · INT8 and INT4 inside the Aria decoder

**Use INT8 as the leading low-precision candidate and retain BF16 as a reference.** INT8 gave the fastest observed median file time and matched BF16 onset F1. INT4 saved another 18.56 MiB and won the fixed-work replay, but the file tests did not show a reliable speed advantage over INT8.

## Performance

| Mode | Selected weights | Forced ms/token | 4 s file | 45 s file | Throughput on 45 s | 12 validation runs combined |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Stock | 148.50 MiB | 1.955 | 353 ms | 6.938 s | 6.49× | 34.40 s |
| BF16 | 74.25 MiB | 1.527 | 291 ms | 5.921 s | 7.60× | 29.19 s |
| INT8 | 38.29 MiB | 1.355 | 276 ms | 5.430 s | 8.29× | 27.16 s |
| INT4 | 19.72 MiB | 1.249 | 290 ms | 6.042 s | 7.45× | 27.62 s |

All four modes returned 1,890 stitched tokens on the long file. INT8 ranged from 4.98 to 6.12 s and INT4 from 4.91 to 6.35 s. With four passes and overlapping ranges the ordering is uncertain. The 12 individual segment runs generated different amounts of output, with 9,170 returned tokens for INT8 and 9,202 for INT4.

The short-file Nsight Systems traces each confirmed 18 projection calls during prefill and 1,512 inside CUDA graphs over 84 decode steps. Summed projection time per selection was 254 µs for INT8 and 149 µs for INT4. The 105 µs gap closely matches the 106 µs difference in fixed-work decoder time. That saving is small relative to total file time and host-side variability. Both graphs still execute Aria's other layers, and the normal file loop also runs token selection, stopping checks and prompt handling.

## Quality against 1,035 MIDI note attacks

| Mode | Onset F1 | Extra / missed attacks | Sustained ending F1 | Pedal F1 | Velocity MAE |
| --- | ---: | ---: | ---: | ---: | ---: |
| Stock | 99.22% | 4 / 12 | 94.20% | 88.89% | 2.15 |
| BF16 | 99.32% | 2 / 12 | 94.39% | 90.53% | 2.13 |
| INT8 | 99.32% | 2 / 12 | 94.63% | 89.47% | 2.14 |
| INT4 | 99.03% | 9 / 11 | 93.88% | 89.30% | 2.23 |

No validation run hit the token limit. Input hashes matched Experiment 3. A second assignment solver checked all 192 event comparisons. Use this run's batch-one stock scores for comparisons because Experiment 3 used batches of twelve. Small differences on these twelve opening passages do not establish that quantization improves accuracy. The next useful check is whether INT8 retains its onset quality with only 100–150 ms of lookahead.

## What changed

We quantized the same 18 matrices as the [BF16 experiment](experiment5.md). These are the combined self-attention QKV and the two MLP projections in each of six decoder layers, 38,928,384 parameters altogether. The encoder, cross-attention, vocabulary head and KV cache retain the baseline configuration. These are **weight-only** modes. They do not use integer activations or quantize every model weight.

The CUDA kernel from Experiment 5 reads packed weights directly during single-token generation. For each group of 128 weights, one FP32 scale maps the largest absolute weight to 127 or 7. INT4 stores two values per byte. The kernel accumulates in FP32 and the wrapper returns BF16. Multi-token prompt prefill temporarily unpacks each projection for a dense operation. Its cost is included in the file timings. No persistent dense copy is retained by the replacement module.

Each layer checks its packed representation against the original quantizer and validates a random input against an FP64 multiplication with reconstructed weights. That check tests the implementation. The MIDI evaluation tests the effect of the approximation.

## Timing protocol

Same RTX 4050 Laptop GPU, WSL, compiled batch-one BF16 autocast and 4,096-position cache as Experiment 1. All modes use the original stopping and token-selection logic. No deferred checks, duplicate cleanup beyond upstream or shortened attention cache.

- **File runs.** Four timed passes per model on each preloaded clip after warm-up, rotating which mode runs first. Each mode reproduced its own warm-up hash on every timed pass. Stock and BF16 hashes also matched Experiment 5. The four-second recording shares its opening with the 45-second one. Times include preprocessing from mono PCM through stitched events, excluding compilation, weight packing, file I/O and MIDI serialization. The storage figures cover the selected weights and scales only. All four models shared the process, so peak device memory cannot be attributed to a single model.
- **Fixed work.** Replay the same 64 forced positions of long-1 from Experiment 4, excluding prefill, event selection and stopping. Nine measured repetitions per mode after warm-up. This isolates decoder execution and dispatch, without generating a usable transcript.
- **Quality.** Use all 12 validation recordings from Experiment 3. Each variant transcribes one full 30-second input from the start token. Score only seconds 10–20 against aligned MIDI, matching pitch or pedal direction within 50 ms. Pool event counts across recordings. This is an offline quality test. It does not repeat the lookahead sweep. Recorded segment times include generation through the upstream boundary, so they are not 30-second file throughput.

## Reproduction

Run from the repository root using the Experiment 1 WSL environment, compiled long-1 fixture and Experiment 3 input files. The results directory holds the [timings and counters](results6/summary.json), [per-recording scores](results6/scores.csv) and [fixed-work trials](results6/forced.json). Raw event data, binaries and Nsight exports stay under build/experiment6.

~~~bash
source ~/aria-bench1/bin/activate
mkdir -p build/experiment6
/usr/local/cuda/bin/nvcc -std=c++17 -O3 -arch=sm_89 --shared -Xcompiler=-fPIC --cudart shared benchmarks/gemv5.cu -lcublas -o build/experiment6/gemv.so
python benchmarks/run6.py
bash benchmarks/trace6.sh
python benchmarks/forced6.py
python benchmarks/score6.py
~~~
