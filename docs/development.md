# Native development

Use an x64 MSVC developer prompt with the Windows SDK, a compatible CUDA toolkit including cuBLAS and cuFFT, CMake 3.25+ and Ninja on PATH. Include the CUDA DLL directory (bin/x64 on the tested CUDA 13.4 toolkit). The presets build for the visible GPU. For an explicit target, append `-DCMAKE_CUDA_ARCHITECTURES=89` at configure time for the RTX 4050. Keep the research environment independent.

```powershell
cmake --preset release
cmake --build --preset release
ctest --preset release
.\build\native\release\orpheus-bench.exe
```

Use `debug` in place of `release` for debugging. Each preset has a separate tree under `build/native`. Disable tests with `-DBUILD_TESTING=OFF` or benchmarks with `-DORPHEUS_BUILD_BENCHMARKS=OFF`. CMake downloads the hash-pinned miniaudio 0.11.23 header and looks for nlohmann_json 3.12, fetching a pinned archive when needed. For an offline miniaudio build, pass `-DFETCHCONTENT_SOURCE_DIR_MINIAUDIO=<directory containing miniaudio.h>`. No checkpoint, Python interpreter or sibling project is required for the default tests. See [model preparation](model-format.md) to enable the full GPU weight tests and [M7](m7.md) to run the file CLI.

On the original development machine the toolkit and build tools live under the ignored `build/` directory. In an x64 developer PowerShell at the repository root, set these paths before the commands above. Keep this local toolchain when cleaning native builds.

```powershell
$env:CUDA_PATH = (Resolve-Path build/cu134).Path
$env:Path = "$(Resolve-Path build/tools/Scripts);$env:CUDA_PATH\bin;$env:CUDA_PATH\bin\x64;$env:CUDA_PATH\compute-sanitizer;$env:Path"
```

## Test conventions

Keep internal headers under `src/`. Add each native test with `orpheus_test(name source label)` and return a nonzero status on failure, including in Release. Use `ctest --preset release -L gpu` for device tests. GPU tests share a CTest resource lock. The smoke test launches a CUDA impulse kernel, checks the squared norm with cuBLAS and verifies every output bin of a cuFFT real transform.

The `cpu` label covers tensor metadata, model schemas, malformed files and quantization. The GPU runtime test covers ownership, transfers, scratch alignment and reuse, events, and strided reads in a CUDA kernel. Run a separate memory check with NVIDIA Compute Sanitizer installed.

```powershell
compute-sanitizer --tool memcheck --leak-check full --error-exitcode 1 .\build\native\release\test_runtime.exe
```

## Runtime contracts

- Keep the same CUDA device current while using its resources. `device_profile()` samples available memory at query time.
- A move-only `DeviceBuffer<T>` owns its allocation. Its spans and tensor views borrow the allocation and must never be dereferenced on the CPU. Keep both ends of a queued transfer alive and avoid modifying them until completion.
- `TensorView` stores element strides. For example, `cache.slice<1>(0, 512)` on a contiguous [12, 4096, 64] tensor retains a head stride of 262144. Pass that stride and the logical length to the kernel. Reshaping a noncontiguous view fails.
- Reserve typed regions in a fixed-size `ScratchArena` with byte alignment up to 256. Rewinding resets the cursor and preserves the high-water mark. Order reuse on the same stream or record an event after the last use and make the next stream wait on it. Rewinding itself provides no synchronization.

## Benchmark conventions

Keep native benchmarks under `benchmarks/native/`. Run a Release build outside the profiler on an idle GPU. Save stdout as JSON Lines with the git revision, power mode and driver version alongside the run. One row describes one workload and includes device, CUDA driver API and runtime versions, input size, warmup and sample counts, median and nearest-rank p95. Report GPU event timings separately from host wall time. Compare identical workloads and verify outputs outside the timed region.

The initial benchmark times 16 MiB device fills, excluding setup, warmup and result download. It checks the entire output before reporting. This tests the measurement harness only. It provides no estimate of model throughput.

Use [the M3 reference harness](decoder-ops.md) for individual CUDA operations. The default `ops` test uses synthetic inputs without any checkpoint. The optional `ops_reference` test and `orpheus-bench --ops` use the same per-operation comparisons against a saved PyTorch fixture.

The [native decoder](decoder.md) adds checkpoint-free `policy` and `attention` tests and an optional replay of real attention inputs. Each configured precision with decoder fixtures adds generation, graph layout, replay and [live preview](decoder.md#live-window-previews) checks. Run `ctest --preset release -R preview` to isolate the preview tests.

Use `orpheus-decoder` for saved-window generation, strict comparison and eager timings. Use `orpheus-graphs` for the [layout and preparation benchmarks](../benchmarks/native/m5-graphs.md).

## Attention checks

The default `attention` test compares causal and cross-attention to an independent FP64 calculation over the original QKV rows. The elementwise tolerance is `1e-5 + 0.004 * abs(reference)`. It covers lengths from 1 through 4096, NaNs beyond the valid prefix, stale cache contents after rewind, different K/V head strides, a suffix prefill, and inactive positions. It requires bit-equivalent numerical values for each row of 439-token prefill versus cached one-token attention.

For model-derived inputs, first generate the [M4 reference and validation probes](decoder.md#diagnose-individual-validation-failures). In the research environment run `python tests/reference/attention.py`. This replays the upstream prefix to the first divergent choice in four windows, checks the exact stored logits, then saves the queries, valid keys and values, and upstream output for all six layers. In the Windows developer shell run

~~~powershell
cmake --preset release "-DORPHEUS_ATTENTION_FIXTURE:FILEPATH=$PWD/build/m4-attention.safetensors"
cmake --build --preset release
ctest --preset release -R attention -V
~~~

The optional test applies the [M3 BF16 tolerance](decoder-ops.md#verification) to identical attention inputs. The remaining self-cache capacity is poisoned. Clear `ORPHEUS_ATTENTION_FIXTURE` to disable it.
