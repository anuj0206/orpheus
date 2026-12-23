# Native development

Use an x64 MSVC developer prompt with the Windows SDK, a compatible CUDA toolkit including cuBLAS and cuFFT, CMake 3.25+ and Ninja on PATH. Include the CUDA DLL directory (bin/x64 on the tested CUDA 13.4 toolkit). The presets build for the visible GPU. For an explicit target, append `-DCMAKE_CUDA_ARCHITECTURES=89` at configure time for the RTX 4050. Keep the research environment independent.

```powershell
cmake --preset release
cmake --build --preset release
ctest --preset release
.\build\native\release\orpheus-bench.exe
```

Use `debug` in place of `release` for debugging. Each preset has a separate tree under `build/native`. Disable tests with `-DBUILD_TESTING=OFF` or benchmarks with `-DORPHEUS_BUILD_BENCHMARKS=OFF`. No checkpoint, Python interpreter or sibling project is required for these targets.

## Test conventions

Keep internal headers under `src/`. Add each native test with `orpheus_test(name source label)` and return a nonzero status on failure, including in Release. Use `ctest --preset release -L gpu` for device tests. GPU tests share a CTest resource lock. The smoke test launches a CUDA impulse kernel, checks the squared norm with cuBLAS and verifies every output bin of a cuFFT real transform.

## Benchmark conventions

Keep native benchmarks under `benchmarks/native/`. Run a Release build outside the profiler on an idle GPU. Save stdout as JSON Lines with the git revision, power mode and driver version alongside the run. One row describes one workload and includes device, CUDA driver API and runtime versions, input size, warmup and sample counts, median and nearest-rank p95. Report GPU event timings separately from host wall time. Compare identical workloads and verify outputs outside the timed region.

The initial benchmark times 16 MiB device fills, excluding setup, warmup and result download. It checks the entire output before reporting. This tests the measurement harness only. It provides no estimate of model throughput.
