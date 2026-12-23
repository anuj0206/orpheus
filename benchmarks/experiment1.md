# Experiment 1 · Aria-AMT on an RTX 4050 Laptop GPU

The target to beat is the compiled batch-one path on the same PCM, with output quality checked alongside speed. For numerical debugging use eager intermediates and forced tokens. Keep separate reference outputs for each mode.

## Baseline to beat

| Excerpt | Eager median | Compiled median | Compiled throughput | Speedup |
| --- | ---: | ---: | ---: | ---: |
| 4 s, 16 note-ons | 1.001 s | 0.317 s | 12.63× | 3.16× |
| 45 s, 371 note-ons | 20.888 s | 6.778 s | 6.64× | 3.08× |

The compiled long runs ranged from 6.745 to 6.810 s. The eager range was 19.669 to 21.857 s. Output hashes were stable across all five passes per music clip within each mode. First use of the compiled path took 29.592 s on the short clip, including compilation, after 2.309 s of model setup. Warm compiled peak PyTorch allocation on the long clip was 797 MiB with 1090 MiB reserved. Driver and non-PyTorch allocations are excluded.

| Profiled time over four windows | Eager | Compiled |
| --- | ---: | ---: |
| Mel | 13.3 ms | 13.1 ms |
| Encoder | 51.9 ms | 51.2 ms |
| Prompt prefill | 43.8 ms | 42.6 ms |
| Decode after prefill and token policy | 19.53 s | 6.18 s |
| Total profiled pass | 19.69 s | 6.49 s |

These are stream elapsed intervals including CPU dispatch gaps. The decode interval includes host waits and token handling. Its 95% share in the compiled trace motivates separating kernel time from host synchronization next. The 1897 compiled selections include four prefill predictions. The remaining 1893 steps averaged 3.27 ms each. A 10× offline target allows 4.5 s total, about 2.2 ms per step if other costs and token count stay fixed.

The short outputs agreed exactly. The long runs started with identical captured tensors and diverged during first-window generation. Subsequent prompts differed. All 371 note-ons and releases paired by pitch and occurrence. One onset shifted 10 ms and one velocity differed by five. Eight releases shifted 10 ms and one shifted 40 ms. Compiled produced an extra pedal-off at 44.99 s. Use these observations as comparison data, not a universal tolerance.

Six seconds of zeros filled the context in both modes. Each generated 4094 steps before overflow and returned zero notes after cleanup. The eager trace took 49.059 s and compiled took 14.792 s. In the compiled trace 2612 selections were pedal-off. Test an exact-zero bypass on idle input and a bounded repetition guard separately. Preserve active notes and pedal state through silence. Never bypass a pending release just because the next block is quiet.

Raw results are in [eager](eager1.json), [compiled](compiled1.json) and [fixture comparison](comparison1.json).

## Scope

The harness calls upstream [transcribe_file and process_segments](https://github.com/EleutherAI/aria-amt/blob/a1ab73fc901d1759ec3bc173c146b3c6a3040261/amt/inference/transcribe.py) including the original segmentation, prompt handling, cache, BF16 autocast, token policy, silence handling and stitching. It runs one file synchronously from preloaded mono 16 kHz PCM. A reader supplies samples instead of FFmpeg. A local queue adapter copies prompts and returns results in process. Progress bars are disabled. The timer covers segmentation through reconciled events with CUDA synchronized at the endpoints. It excludes imports, model setup, source audio loading, resampling, worker IPC, MIDI serialization and display.

These are engine timings. The POSIX multiprocessing CLI, quantization and max-autotune are outside this comparison. Both modes disable cuDNN SDPA because Torch 2.5 failed to find an execution plan for masked prefill on this setup. Compiled mode applies upstream's reduce-overhead, fullgraph setting only to decode_token. Music results use three uninstrumented warm runs after first use and a separate traced run. Digital silence is a single instrumented failure test per mode, so same_output is false when repeatability was not tested. Times vary with laptop power, temperature and clock speed. No claims about other recordings or live accuracy follow from these runs.

## Repeated-token diagnosis

The [decoder trace](decoder1.json) reproduces the earlier Windows probe on Torch 2.8.0+cu128. For each cutoff the original stop, length, first ten IDs and filtered note triples matched. Both FP32 encoders and mel calculations agreed exactly on these inputs. Across 592 forced steps the maximum absolute logit difference was 0.00003243, with no argmax changes. Free cached and uncached FP32 sequences matched exactly.

| Audio ms | Raw FP32 | Pedal boost | Add ID adjustment | Use 20 s stop | BF16 | BF16 at zero |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1150 | 14 | 14 | 14 | 124 | 126 | 11 |
| 1200 | 512 | 512 | 26 | 512 | 512 | 11 |
| 1300 | 12 | 14 | 14 | 160 | 172 | 11 |
| 2000 | 54 | 56 | 56 | 512 | 512 | 53 |

Each cell counts generated tokens including the terminating token. The first three columns stop at the observed audio boundary. The first five put the recording at second ten. The last moves the same PCM to second zero and all four then reach EOS. A count of 512 is a diagnostic safety cap. The official file runs use the original 4096-position context instead. Trace timings include instrumentation and are unsuitable for comparing speeds.

At 1200 ms the raw sequence contained 434 pedal tokens and 363 overlapping runs of four consecutive pedal-off IDs (389). The cache did not induce this loop. The boost alone did not fix it. Recalculating IDs with the observed cutoff stopped after 26 steps, but extending the boundary to 20 seconds exposed repetition again. Silence reconciliation runs after generation and cannot refund that compute. This isolates a failure condition without proving a training-level cause.

## Reproduction

Use the README checkout and checkpoint. SHA256 of piano.safetensors is `089d3129dbe93246aeda55efe668c8a48af08afaf9dd15c64cef0a07c0fb30a4`. Start from the repository root. The measured system used Ubuntu 24.04 under WSL, driver 582.05, Windows Balanced power scheme, Python 3.11.18, Torch 2.5.0+cu124 and Triton 3.1.0. File runs seed Python, NumPy and Torch with 42 before each pass. Use a fresh environment with the locked dependencies and the pinned upstream source on disk.

~~~bash
uv venv --python 3.11 ~/aria-bench1
source ~/aria-bench1/bin/activate
uv pip install -r benchmarks/requirements1-wsl.txt --extra-index-url https://download.pytorch.org/whl/cu124 --index-strategy unsafe-best-match
python benchmarks/file1.py --compile --repeats 3 --out build/compiled
python benchmarks/verify1.py build/compiled
python benchmarks/file1.py --repeats 3 --out build/eager
python benchmarks/verify1.py build/eager
python benchmarks/compare1.py
~~~

The input is the first 4 or 45 seconds of upstream tests/test_data/maestro.wav or 6 seconds of exact zeros. The long run processes four windows beginning at 0, 10, 20 and 30 seconds. Local build directories contain each window's PCM, log-mel, encoder output and first logits before adjustment in safetensors plus prompt, selected IDs, raw events and final stitched sequences in JSON. Fixtures stay local. The verifier checks shapes, finite values, exact PCM and padding, stop conditions, counts, repeated output hashes and median throughput. The comparison uses same-pitch occurrence order for event deltas. Neither output is a ground-truth annotation.

To repeat the diagnostic with the original Windows environment, install the extra dependencies into an isolated overlay and run from PowerShell.

~~~powershell
$py="../neural-audio-inference-engine/.mimi/Scripts/python.exe"
uv pip install --target build/probe-deps --python $py "ariautils @ git+https://github.com/EleutherAI/aria-utils.git@7c815755c6889a784b6a1b3343e9e8daa3e7d128" librosa==1.0.1 orjson==3.13.0 numpy==2.2.6
$env:PYTHONPATH="$PWD/build/probe-deps"
& $py benchmarks/decoder1.py
~~~
