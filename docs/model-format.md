# Orpheus model preparation

The native toolchain targets the Aria-AMT piano-medium-double-1.0 checkpoint. Complete the [native build](development.md) first. The converter and inspector run entirely on the CPU. They use the original Safetensors container with an Orpheus-specific tensor schema. The standalone runtime loads a prepared file without Python, the original checkpoint or an upstream checkout.

## Prepare and inspect

Run in the same developer shell as the build. The source checkpoint download is in the [research setup](../README.md). Pass an unused destination path. Conversion refuses existing outputs and writes a temporary file before publishing the result. The BF16 comparison file is optional.

```powershell
$bin = ".\build\native\release"
& "$bin\orpheus-inspect.exe" piano.safetensors
& "$bin\orpheus-convert.exe" piano.safetensors build/piano-int8.safetensors --precision int8
& "$bin\orpheus-convert.exe" piano.safetensors build/piano-bf16.safetensors --precision bf16
& "$bin\orpheus-inspect.exe" build/piano-int8.safetensors --list
```

The inspector checks the index, schema and byte ranges. The runtime additionally checks tensor contents before GPU allocation. On Windows, leave the CUDA runtime DLL directory on PATH for GPU tests and benchmarks.

## Version 1

All shapes and keys are defined in [schema.cpp](../src/model/schema.cpp). The source has 168 FP32 tensors. Strip a single optional `_orig_mod.` prefix per name and reject collisions. In each of the six decoder blocks, concatenate self-attention query, key and value matrices along the output dimension. Keep encoder attention and decoder cross-attention separate.

| Decoder suffix | Shape | INT8 scale shape |
| --- | --- | --- |
| `attn.combined_qkv.weight` | 2304 × 768 | 2304 × 6 |
| `mlp.0.weight` | 3072 × 768 | 3072 × 6 |
| `mlp.2.weight` | 768 × 3072 | 768 × 24 |

The two variants differ only in these 18 projections. All 138 remaining tensors stay FP32. The BF16 variant rounds the original FP32 values to nearest with ties to even. For INT8, replace the final `.weight` with `.scales` to find the FP32 scales. Within each row, form groups of 128 contiguous weights. Match the [Experiment 6 packer](../benchmarks/gemv5.py) with FP32 operations.

```text
peak  = max(max(abs(group)), 1e-12f)
scale = peak * (1.0f / 127.0f)
q     = clamp(round_to_nearest_even(group / scale), -127, 127)
```

The reciprocal multiply matches PyTorch CUDA scalar division. Direct FP32 division of the peak by 127 can change the scale bits.

| Metadata key | INT8 | BF16 |
| --- | --- | --- |
| orpheus_version | 1 | 1 |
| architecture | aria-amt/piano-medium-double-1.0 | aria-amt/piano-medium-double-1.0 |
| layout | row-major | row-major |
| precision | int8 | bf16 |
| quantization | symmetric-int8 | none |
| group_size | 128 | 0 |

Metadata values are strings. The reader supports little-endian 64-bit hosts, a 1 MiB maximum header, and the nonempty F32, I8 and BF16 tensors used here. Tensor offsets are relative to the payload. The loader checks finite floating-point values, positive scales and the symmetric INT8 range. It does not authenticate a checkpoint.

Starting with M4 the loader compacts the staging buffer in file offset order. It rounds the 30 FP32 decoder attention matrices and the vocabulary projection to BF16 once, saving 40,641,024 bytes on device. M6 additionally rounds 36 encoder linear weights and two convolution weights to BF16, saving 86.625 MiB. The 18 prepared decoder projections, embeddings, biases, norms and scales retain their file types. Use `Model::index()` for the immutable device allocation and `SafeFile::index()` for disk offsets. Both layouts have 256-byte aligned offsets. The historical M2 measurements below used the file layout on the GPU.

## Validation and timing

Enable GPU round-trip tests by setting either or both paths. CMake caches them until cleared. These tests exercise typed views and compare each downloaded tensor to the file bytes or their CUDA BF16 round-to-nearest equivalent.

```powershell
cmake --preset release "-DORPHEUS_INT8_MODEL:FILEPATH=$PWD/build/piano-int8.safetensors" "-DORPHEUS_BF16_MODEL:FILEPATH=$PWD/build/piano-bf16.safetensors"
cmake --build --preset release
ctest --preset release
& "$bin\orpheus-bench.exe" --load build/piano-int8.safetensors
& "$bin\orpheus-bench.exe" --load build/piano-bf16.safetensors
```

Run each benchmark in a fresh process. The first sample includes CUDA context initialization. Eleven subsequent samples each release and reload the model. The filesystem cache is uncontrolled. The timer covers the model load call through upload synchronization and host staging cleanup. It excludes conversion, process launch, model destruction and inference. The Windows peak working set covers the entire process. Device weight bytes exclude CUDA context and future inference workspace costs.

For an independent check, use a research environment with CUDA PyTorch and Safetensors. This compares every output byte to the original tensors or the Experiment 6 CUDA conversion, including all scales.

```powershell
python tests/reference/weights.py piano.safetensors build/piano-int8.safetensors build/piano-bf16.safetensors
```

## M2 baseline

Windows x64 Release, RTX 4050 Laptop GPU, driver 582.05, CUDA compiler 13.4.92, MSVC 19.51. The source SHA-256 was `089d3129dbe93246aeda55efe668c8a48af08afaf9dd15c64cef0a07c0fb30a4`. Both prepared payloads matched PyTorch 2.5.0+cu124 byte for byte. Both survived complete GPU round trips with zero Compute Sanitizer memcheck errors or leaks.

| Artifact | Tensors | GPU weights | Peak process working set | Conversion | First load | Warm p50 | Warm p95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [INT8](../benchmarks/native/m2-int8.jsonl) | 174 | 315.66 MiB | 434.67 MiB | 2.32 s | 1.67 s | 1.61 s | 1.70 s |
| [BF16](../benchmarks/native/m2-bf16.jsonl) | 156 | 351.62 MiB | 470.77 MiB | 2.16 s | 1.75 s | 1.69 s | 1.82 s |

Conversion and first load are single observations each. The 11 warm loads per file put the nearest-rank p95 at the slowest observed load. Host staging allocation and file reading dominated both modes, with medians of 1.25 s for INT8 and 1.31 s for BF16. Compare future startup changes on the same machine and storage. These figures exclude transcription.
