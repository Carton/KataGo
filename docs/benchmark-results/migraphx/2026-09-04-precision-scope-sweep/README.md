# MIGraphX precision-scope sweep — 2026-09-04

## Decision

Use the following C7 scope as MIGraphX's automatic middle tier between whole-graph FP16 and
FP32:

```text
convolution,dot,reshape,transpose,slice,gather,multibroadcast,concat,identity,add,softmax
```

C7 leaves `mul`, `sigmoid`, `pow`, `reduce_mean`, `sqrt`, `div`, `reduce_sum`, and `reduce_max`
in FP32. On the current worst observed network, s11341M, it lowers the production-style quick
19x19 margin from all-FP16's failing 1.020x to 0.492x, passes a full 2,247-position 19x19 test at
0.503x / 0.480x, and passes the 231-position rectangle quick test at 0.526x / 0.265x. Values are
reported as the worst error divided by KataGo's configured limit; <=1 passes.

The cost is small: in the controlled three-way raw benchmark C7 retains 98.49% of all-FP16
throughput (395.34 vs 401.41 nn eval/s) while running 38.06% faster than the old
`convolution,dot` fallback (286.35 nn eval/s). In a real local-contribute training run, three
equal post-canary 120-second windows were 392.734, 392.401, and 392.234 nn eval/s: mean 392.456,
sample SD 0.255, CV 0.065%. This retains 98.15% of the prior clean all-FP16 local result
(399.875 mean) and is 36.13% above the formal server's old-fallback weighted result (288.290),
with the caveat that those production figures use different network generations and server runs.

## Why the formal run was only 29X

The formal s11341M log proves that whole-graph FP16 failed the client error gate, after which the
old automatic fallback rebuilt the graph with `quantizeOps = convolution,dot`. Across 117 clean
training-only performance windows, that fallback processed 9,706,548 evaluations in 33,669.4
seconds, for a weighted 288.290 nn eval/s. Later ~19X windows in the same log included rating-net
evaluators and are a separate mixed workload. The 29X result therefore does not contradict the
earlier ~400 all-FP16 result; it is a different precision program selected for a newer network.

The paused formal client was not a compute contaminant. A host-namespace check identified PID
1264151 as the official ROCm `katago contribute` process in `T/Tl` (stopped) state. Its DRM fdinfo
reported only 668 KiB resident VRAM and 712,720 KiB resident GTT; the roughly 721 MB shown in the
KFD process table is therefore integrated-GPU unified-memory accounting, not comparable to
discrete-VRAM residency. During and after the controlled test, the stopped process remained while
`rocm-smi` reported 0% GPU use after the test client exited.

## Operator-level finding

The parsed s11341M MIGraphX graph contains 516 `mul`, 68 `div`, 67 each of `sqrt` and
`reduce_mean`, 66 `pow`, and 61 `sigmoid` instructions. RMSNorm appears repeatedly as
`pow -> reduce_mean -> add(epsilon) -> sqrt -> div -> mul`; SiLU/gating and RoPE/attention
scaling also use global `mul`. Adding global `mul` to the otherwise safe layout scope changes
the quick result from 0.843x / 0.465x to a failure at 1.150x / 1.380x. This is the decisive
negative result.

MIGraphX's `truncate_float` is operator-type based. For every selected instruction it inserts
FP16 conversions on floating inputs and a conversion back to the original output type; later
optimization can remove redundant boundaries. Selecting the layout operators connects the large
half-precision `dot`/`convolution` islands. Selecting `add` and `softmax` recovers nearly all of
the remaining performance, while excluding global `mul` and the normalization/reduction types
keeps the sensitive path in FP32. The improved error after adding `add` is empirical and
non-monotonic, not a mathematical guarantee that more FP16 is always safer.

## Correctness evidence

| Scope / model | Dataset | Positions | 99% margin | Worst max margin | Result |
|---|---|---:|---:|---:|---|
| all / s11341M | 19 quick | 669 | 1.020x | 0.874x | FAIL |
| all / s11341M | 19 full | 2,247 | 0.969x | 0.993x | PASS, effectively no reserve |
| old fallback / s11341M | 19 quick | 669 | 0.747x | 0.454x | PASS |
| C7 / s11341M | 19 quick | 669 | 0.492x | 0.344x | PASS |
| C7 / s11341M | 19 full | 2,247 | 0.503x | 0.480x | PASS |
| C7 / s11341M | rectangle quick | 231 | 0.526x | 0.265x | PASS |
| C7 / s11001M | actual contribute gate | 900 across 19 + rectangle | — | — | PASS twice |

Both C7 s11341M finalist tests used independently recomputed backend FP32 outputs. A saved FP32
reference was used only to screen intermediate scopes; a validation rerun reproduced C1's numbers
exactly before that shortcut was used. The final full and rectangle runs did not use the shortcut.

## Performance evidence

The primary raw benchmark used s11341M, 19x19, batch 10, 200 measured iterations plus 30 warmup
iterations, and a 3x3 Latin-square order:

| Scope | Runs (nn eval/s) | Mean | Sample SD | Relative to all |
|---|---|---:|---:|---:|
| all | 406.573 / 395.245 / 402.401 | 401.406 | 5.729 | 100.00% |
| C7 | 395.794 / 395.211 / 395.011 | 395.339 | 0.407 | 98.49% |
| old fallback | 286.896 / 284.999 / 287.152 | 286.349 | 1.176 | 71.34% |

A second 3x3 finalist Latin square ruled out the single-run ordering ambiguity:

| Finalist | Mean nn eval/s | Sample SD | Quick 99% / max margin |
|---|---:|---:|---:|
| C5: +add | 391.817 | 2.535 | 0.533x / 0.263x |
| C7: +add,+softmax | **396.888** | **1.528** | **0.492x / 0.344x** |
| C10: +add,+sigmoid | 395.776 | 3.704 | 0.533x / 0.263x |

The real local-contribute run used the actual local task API, s11001M, 20 simultaneous training
games, static batch cap 10, no rating nets, and the production 19+rectangle canary. Initialization
and mixed canary/selfplay windows were explicitly excluded. GPU was 100% busy during the included
windows and 0% after the test client exited.

## End-to-end fallback proof

The local server's existing b10c384 demonstrator was temporarily enabled because its all-FP16
program is known to exceed the production gate. The rebuilt default client produced this exact
sequence:

1. Loaded `quantizeOps = all` and failed the relative error gate.
2. Logged `Trying reduced precision configuration ... before falling back to FP32`.
3. Built the complete C7 operator list.
4. Logged `Reduced precision configuration passed error checks` after the same 19+rectangle gate
   (1,800 rows / 1,201 batches).
5. Logged `Testing loaded net okay` and started 20 training games with the C7 evaluator.
6. Exited cleanly; the local server was restored to s11001M enabled and the demonstrator disabled.

This proves the shipped chain is now `all FP16 -> C7 -> FP32`, rather than merely showing that a
manually selected C7 config can pass.

## Measurement correction

`reportPerformanceEvery` was previously checked only by task-fetch loops. With all game slots and
the task queue full, a loop can block in `waitPush` for an entire game, producing irregular windows
of 2–20 minutes despite a configured 120-second interval. The reporter is now also polled by the
independent stop-monitor loop and serialized by a mutex. The rerun emitted exact 120.0-second
windows under queue saturation; the change does not alter search, batching, or inference.

## Limits and operating rule

- The present MIGraphX API still selects by operator type, not KataGo ONNX node name. C7 cannot
  exactly reproduce the official backends' node-scoped FP32 regions.
- Two b11c768 generations and one smaller transformer demonstrate the path, but no static scope
  guarantees every future network. The client gate remains mandatory on every network load.
- If a future model fails C7, the unchanged final branch selects FP32; safety is preserved at the
  cost of throughput.
- Native non-19x19 transformer FP16 remains disabled by default. This work validates the 19x19
  buffer and rectangle-position path used by distributed contribution, not arbitrary static
  9x9/13x13 FP16 programs.
- The historical all-FP16, official ROCm, and formal old-fallback production values were collected
  in different server runs. Use them for magnitude and operational comparison, not a paired
  statistical claim. The raw Latin squares are the controlled paired evidence.

## Published bundle

- [Portable self-contained HTML report](report.html), including the reviewed tables, charts, source
  descriptions, metric definitions, and caveats.
- This Markdown report, intended for source review and long-term repository history.

The large raw logs, generated MIGraphX programs, caches, and local-server run directories remain in
the ignored local `benchmark-results/migraphx-precision-sweep-20260904/` experiment directory and
are intentionally excluded from this documentation bundle.
