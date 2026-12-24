# M5.3 · Single-token decoder attention

The [M5.3 split kernels](../benchmarks/native/m53-attention.md) remain opt-in because they changed musical events. The [M5.4 follow-up](../benchmarks/native/m54-numerics.md) preserves reduction order and passes the Q7 and Q8 native checks on the measured device.

## Q1 · Scope and measurement order

Optimize cross-attention first. Freeze that choice while measuring self-attention by valid history length. Keep prefill, projections, KV writes, the token policy, polling and graph replay strategy unchanged. In [the decoder](../src/inference/decoder.cpp), identify decode using the non-null position argument to `block`. A one-token prompt is still prefill. Cross-attention always reads all 1,500 audio positions, regardless of the self-attention position.

The [M5.1 eager long INT8 trace](../benchmarks/native/m5.md#useful-decode-kernels) attributed 38.5% of useful decode kernel time to cross-attention and 18.3% to self-attention. Short-window totals were 39.8 ms and 2.4 ms respectively. The sampled cross-attention call launched 12 blocks and showed 16.7% occupancy. These measurements motivate the experiment. Measure a fresh baseline with [C2 and single-step replay](../benchmarks/native/m5-replay.md) before estimating gains.

## Q2 · Variants

| Variant | Work per head | What the comparison tests |
| --- | --- | --- |
| Reference | [Existing 256-thread block](../src/cuda/kernels/attention.cu) | Current output and cost, retained as fallback |
| One block | One improved block with faster local reductions and memory access | Benefit from local changes alone |
| Split | Multiple blocks over disjoint ranges of keys and values, followed by a merge | Additional parallelism after paying for temporary storage and the second launch |

Share the local computation where practical. The one-block path writes the final result directly. Include the merge in every split timing. Keep the variants selectable independently for each attention kind so comparisons can hold the other kind fixed.

## Q3 · Accuracy of the split reduction

Keep BF16 inputs and output, FP32 intermediate values, the existing `expf` and 1/8 score scale. Each chunk computes a local maximum `m`, sum of weights `s` and 64-component unnormalized weighted sum `v`. Compute the weights relative to `m`. Use the same arithmetic in the one-block variant.

For each head, find the maximum `M` of the nonempty chunks. Set `a[i] = expf(m[i] - M)`. Combine the chunks in a fixed order.

```text
output[d] = sum_i(a[i] * v[i,d]) / sum_i(a[i] * s[i])
```

Round once to BF16 after normalization. Skip empty chunks before computing a scale so no subtraction of two negative infinities occurs. A stopped or invalid device position must give zero self-attention output without touching the cache. Changed addition order can affect close token choices even when the formula is identical.

## Q4 · Launch geometry and loads

Measure 128 and 256 threads per block with 1, 2, 4, 8 and 16 blocks per head. This gives two one-block variants and eight split variants plus the reference. Start with warp shuffles and a short shared-memory reduction across warps. Pair adjacent BF16 loads when aligned, keeping support for separate K and V head strides and a safe fallback for unaligned views. Keep the existing [12, positions, 64] layout.

Partition the valid range into non-overlapping chunks. For 1,500 encoder positions and eight splits, four chunks have 187 positions and four have 188. Validate tails, very short histories and empty chunks. No padding may contribute to softmax.

## Q5 · Scratch lifetime

When splitting is enabled, reserve one aligned FP32 range in the decoder arena before capture. Keep the two scalars and 64-component vector in separate planes if needed for alignment. The largest plan uses 12 × 16 × 66 × 4 = 50,688 bytes (49.5 KiB). Size for the largest selected split, then reuse on the same stream across layers, attention kinds, graph buckets and steps. The reference and one-block plans alone need no split storage.

## Q6 · Dispatch and graph capture

Choose one cross-attention launch configuration and one self-attention configuration per [C2 bucket](decoder.md#cuda-graph-replay) before capture. Choose from the ten variants and the reference based on measurements. A bucket limits the scheduled shape. Read the actual self-attention length on the device and ignore all later positions. Preserve negative-position behavior and protect against out-of-range positions. Keep explicit overrides for tests. Use the reference as a fallback on unvalidated devices or unsupported views. No startup tuning, polling changes or new per-token host readback.

Keep C1 as a fixed-configuration control. Compare scheduling modes with matched attention plans to avoid attributing rounding differences to graph replay.

## Q7 · Correctness and musical fidelity

Keep the [attention tests](development.md#attention-checks) and the current [decoder regression bounds](decoder.md#reproduce-reference-checks). Check the candidate separately against FP64, saved upstream attention inputs, forced logits, free decoding and the [M5.0 divergence cases](../benchmarks/native/m5-parity.md). Cover both INT8 and BF16 models, since the attention operands are BF16 in both.

Test cache rewinds, unaligned and differently strided views, poisoned padding, split and bucket boundaries, final valid slot, empty chunks and inactive positions. Keep existing exact reference checks. Verify that changing only scheduling preserves the output for a fixed attention plan. Run the short, long and silence fixtures with the repetition guard as appropriate and check all twelve labeled windows for new musical differences.

Target exact native tokens. Investigate every difference, including reordered but musically equivalent tokens. Require project owner review before accepting any mismatch. A new musical regression blocks adoption. Report known upstream differences independently.

## Q8 · Timing and adoption

1. Measure the reference, one-block and split operations with CUDA events on the same hardware. Include the merge. Warm each configuration, rotate test order and keep correctness checks outside timed regions.
2. Compare the cross-attention finalists in the actual decoder with self-attention unchanged. Fix the cross-attention choice for the self-attention experiment. Sample short and long histories, including bucket edges. Measure the incremental benefit of the self-attention plan.
3. Compare complete warmed windows and 64-choice controls with C2, full preparation, one step per replay, poll four and the same repetition guard. Interleave the candidates with fresh reference runs. Report median, p95, sample count, workspace, step count and any output changes. Compare the same amount of work before attributing a speedup to the kernel.

Use 36 paired warmed trials for the final comparison. Enable the measured plan automatically on the tested GPU only if both full INT8 window medians drop by at least 5%, neither p95 rises by more than 2%, all checked native tokens match and correctness checks pass. Use nearest-rank p95. Otherwise keep the new path opt-in and report any differences for review. Keep the reference on untested hardware.
