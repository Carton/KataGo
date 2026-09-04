# Benchmark results

This directory contains reviewed benchmark summaries that are useful for understanding and
reproducing performance decisions. Large raw logs, generated model programs, and caches are not
included.

## MIGraphX

### Current result

- [2026-09-04 precision-scope sweep](migraphx/2026-09-04-precision-scope-sweep/README.md)
- [Portable HTML report](migraphx/2026-09-04-precision-scope-sweep/report.html)

This is the current recommended result. It identifies the C7 mixed-precision scope, validates the
`all FP16 -> C7 -> FP32` contribution fallback, and reconciles the formal server's 29X throughput
with the earlier approximately 400 nn eval/s measurement.

### Historical context

- [2026-08-31 initial performance diagnosis](migraphx/2026-08-31-initial-performance-diagnosis/README.md)

The historical report remains useful for its within-MIGraphX NHWC and batch-bucket experiments.
Its absolute comparison with official ROCm predates the later clean-baseline methodology and must
not be used as the current cross-backend conclusion.
