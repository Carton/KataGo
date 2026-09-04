# KataGo MIGraphX performance diagnosis

> [!IMPORTANT]
> This is a historical experiment snapshot. Its within-MIGraphX NHWC and batch-bucket A/B results
> remain useful, but the absolute official-ROCm comparison was later superseded by clean-baseline
> testing. Use the [2026-09-04 precision-scope report](../2026-09-04-precision-scope-sweep/README.md)
> for the current production conclusion.

Tested on 2026-08-31 with the same `kata1-tf3-b11c768-s11001M-d5973M` model
(SHA-256 `1881600caab9e9d85a3dd6a019e9b8e7d2c237b5f984e13ed49a8645be3077c6`),
19x19 boards, FP16, one GPU and one NN server thread. The official comparison binary is the
KataGo 1.18.1 ROCm AppImage, not CUDA.

## Raw NN microbenchmark

`benchmarknn` includes host/device copies and output decoding, but excludes feature generation
and search. Each point is the mean of two runs; every run takes the median of 15 forward passes.

| Backend/layout | Batch 10 (nn/s) | Batch 20 (nn/s) |
|---|---:|---:|
| Official ROCm, NHWC | 332.77 | 324.96 |
| MIGraphX, NCHW | 151.66 | 148.16 |
| MIGraphX, NHWC | 183.75 | 176.83 |

NHWC improves MIGraphX by 21.2% at batch 10 and 19.3% at batch 20. Even after that optimization,
MIGraphX reaches only 54-55% of the official ROCm raw-NN throughput.

## Search-layer benchmark

The search test uses 20 search threads, max batch 20, five positions and 400 visits per position.
Its observed average batch is about 11, matching the local contribution workload more closely.

| Configuration | Bucket shapes | nn/s | visits/s | Avg batch | Batch test |
|---|---|---:|---:|---:|---|
| Official ROCm | dynamic | 324.62 | 278.43 | 11.19 | pass |
| MIGraphX before bucket fix | 10,20 | 117.96 | 101.14 | 11.15 | not rerun |
| MIGraphX intermediate | 8,16,20 | 124.60 | 107.02 | 11.08 | not rerun |
| MIGraphX intermediate | 8,12,16,20 | 151.29 | 129.84 | 11.04 | fail: FP16 cross-shape drift |
| MIGraphX final | 10,12,16,20 | 151.75 | 131.23 | 11.36 | pass |

The final bucket ladder improves MIGraphX search throughput by 28.6% and visits/s by 29.8% over
the original 10/20 ladder. It reaches 46.7% of official ROCm NN throughput and 47.1% of its
visits/s in this search benchmark.

## Changes and validation

- Handle MIGraphX's strided NHWC policy output by materializing contiguous NCHW on the host.
- Default transformer models to NHWC after validating 254 positions against NCHW and ROCm.
- Use a small-cap bucket ladder of 10,12,16,20 for max batch 20.
- Add a reusable quick benchmark script at `tools/benchmark-nn-backends.sh`.
- Rebuild both `cpp/build-migraphx/katago` and `cpp/build-migraphx-distributed/katago`.
- `runnnbatchingtest` passes with the final bucket ladder; the single-shape control also passes.
- General `runtests`, shell syntax and `git diff --check` pass.

## Remaining gap

The official ROCm backend reports CK fused attention and fused residual-add/pre-norm. This local
MIGraphX 2.16 build has `MIGRAPHX_ENABLE_MLIR=OFF`, so it cannot use MIGraphX's rocMLIR attention
fusion. The provided ROCm bundle contains LLVM MLIR libraries but no rocMLIR `rockCompiler`
package. Closing the remaining roughly 2x gap therefore requires a deeper runtime/backend change,
not another KataGo search-thread setting.

The original raw files remain in the local ignored `benchmark-results/20260831-133350/` experiment
directory. This documentation copy intentionally preserves only the reviewed result narrative.
