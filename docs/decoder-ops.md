# M3 · Decoder operations

The [operation interfaces](../src/ops/decoder.hpp) support batch-one prefill and one-token execution. They take device views and enqueue work on one stream. The caller owns all storage. The operation layer does no device allocation during calls. The benchmark arena is a test fixture sized to hold many independent inputs simultaneously. It does not establish the eventual decoder memory requirement.

## Data flow

| Operation | Contract |
| --- | --- |
| Embedding | Add FP32 token and position rows. Use contiguous positions starting at a caller-supplied offset. Host range checks protect positions. An invalid device token writes NaNs to its row. |
| Residual | FP32 state plus BF16 update into FP32, optionally in place. |
| LayerNorm | Two-pass FP32 mean and population variance on 768 features, epsilon 1e-5, FP32 affine parameters. |
| GELU | Error-function variant with BF16 input and output, optionally in place. |
| Dense linear | BF16 input and row-major weights, FP32 accumulation, BF16 output. One cuBLAS handle per stream with an exclusive, aligned 4 MiB workspace. This path currently needs native BF16 support. |
| INT8 linear | For one token, one warp per row uses FP32 accumulation across 128-value groups and returns BF16. For multiple tokens, unpack one matrix into reusable BF16 scratch and call dense linear. |
| QKV and cache | Split the projected [N, 2304] matrix into three borrowed [N, 768] views retaining row stride 2304. Store K and V into the requested [12, N, 64] cache slices, preserving physical head strides. |
| Self-attention | One CUDA block per query and head. FP32 scaled dot products, stable softmax and weighted sum. Query rows align to the end of the valid prefix, including their own position. BF16 output. |
| Cross-attention | Same kernel with all 1500 audio positions visible. Separate Q, K and V projections. |
| Vocabulary | Dense projection from 768 to 3419, returning raw BF16 logits. Pedal bias and token selection belong to M4. |

The cache length comes from the logical view passed to attention. For an existing prefix of length P and N new tokens, write to `cache.slice<1>(P, N)` and attend over `cache.slice<1>(0, P + N)`. Query i can see P + i + 1 keys. Passing the full capacity as the valid length would give incorrect results.

## Reproduction

Build the [native targets](development.md) first. The default `ops` GPU test needs only CUDA. For the full checks use [both M2 models](model-format.md), the [Experiment 1](../benchmarks/experiment1.md) `build/compiled/long-1` JSON and Safetensors pair, and the research Python environment with CUDA PyTorch, Safetensors, upstream Aria and ariautils. Run from the repository root.

```powershell
python tests/reference/ops.py
cmake --preset release "-DORPHEUS_INT8_MODEL:FILEPATH=$PWD/build/piano-int8.safetensors" `
    "-DORPHEUS_BF16_MODEL:FILEPATH=$PWD/build/piano-bf16.safetensors" `
    "-DORPHEUS_OP_FIXTURE:FILEPATH=$PWD/build/m3.safetensors"
cmake --build --preset release
ctest --preset release
$inputs = @("build/piano-int8.safetensors", "build/piano-bf16.safetensors", "build/m3.safetensors")
.\build\native\release\orpheus-bench.exe --ops @inputs
```

Regenerate the local fixture after changing either model or the prompt. Clear `ORPHEUS_OP_FIXTURE` to disable the optional operation test. Python runs only during fixture generation. The reference harness and CLI use the [same comparisons](../benchmarks/native/ops.cpp).

## Verification

The synthetic test exercises constant LayerNorm inputs, vocabulary endpoints, invalid IDs, non-multiple-of-four GEMV rows, large equal attention logits, prefill after a prefix, nonzero cache writes and position 4095. Unused cache slots contain NaNs in the short-prefix test. NVIDIA Compute Sanitizer reported zero errors or hazards for memcheck, initcheck, racecheck and synccheck on this test. Memcheck also passed on the full reference run.

The [reference generator](../tests/reference/ops.py) uses the 439-token prompt and saved encoder features. It produces 55 tensors for 62 checks. Each operation gets isolated inputs. All six layers' weights see the same layer-zero activation probes. The vocabulary head uses the last normalized probe. These checks do not run a complete decoder or predict selected tokens.

Each finite result must satisfy `abs(actual - reference) <= atol + rtol * abs(reference)` elementwise. The harness reports maximum absolute error and RMSE.

| Check | atol | rtol | Reference |
| --- | ---: | ---: | --- |
| Embeddings, casts, residual, cache, unpack | 0 | 0 | Exact values |
| LayerNorm | 1e-5 | 1e-4 | PyTorch FP32 |
| INT8 GEMV | 1e-4 | 0.004 | Reconstructed weights and FP64 dot products, saved in FP32. Tolerance includes final BF16 rounding. |
| Other BF16 outputs | 1e-4 | 0.008 | PyTorch BF16 linear and GELU, or FP32 math attention rounded to BF16 |

See the [measured results and questions for review](../benchmarks/native/m3.md).
