# KataGo MIGraphX + rocMLIR 正确性验证报告

日期：2026-09-02  
结论适用范围：AMD Ryzen AI Max+ 395 / Radeon 8060S（gfx1151）、当前 kata1 tf3 网络、固定 batch 10、19x19 distributed contribute。

## 结论

当前构建可以用于 **kata1 的 19x19 distributed contribute**。真实客户端完成了启动自检、持续对局、SGF/NPZ 上传和服务端入库；当前网络的 FP16、FP32、固定 batch 10、19x19 buffer、并发 batching、8 种 symmetry 和绝对输出参考检查均未发现错误。

不能把结论扩大成“任意棋盘尺寸的 MIGraphX FP16 都通过”。使用独立 9x9 NN buffer 时，当前 tf3 网络的 MIGraphX FP16 在 KataGo `testgpuerror` 的 winrate 99% gate 上轻微失败：2.00766%，阈值为 2.0%。同项 MIGraphX FP32 完全通过，官方 ROCm FP16 也通过。因此：

- 当前 kata1 contribute 固定 19x19 buffer，且本地真实对局全部为 19x19，不触发该失败路径。
- 原生 9x9 分析、GTP 或任何把 Transformer NN buffer 改成非 19x19 的程序，现在默认自动回退到 FP32；只有显式设置 `migraphxAllowFP16ForNon19x19=true` 才会走尚未验证的小 buffer FP16 路径。
- 13x13 FP16 虽通过，但 winrate 99% 为 1.99752%，只剩 0.999 倍 gate 裕量，也不应无条件推广。

## 被测对象

| 项目 | 值 |
|---|---|
| KataGo revision | `5d8374d1bc9cf341969d28cb6ed2ac52c6f51783` |
| 二进制 | `cpp/build-migraphx-native-distributed/katago` |
| backend | MIGraphX(ROCm)，distributed enabled |
| 网络 | `kata1-tf3-b11c768-s11001M-d5973M.bin.gz` |
| 网络 SHA-256 | `1881600caab9e9d85a3dd6a019e9b8e7d2c237b5f984e13ed49a8645be3077c6` |
| 模型内部名称 | `b11c768h12nbt3tflrs-fson-silu`，model version 17 |
| GPU | AMD Radeon 8060S Graphics，gfx1151 |
| MIGraphX | 2.16.0，tweak `4bcfe75-dirty`，包含 gfx11 FP32 attention fallback patch |
| ROCm runtime | KataGo ROCm 7.14 gfx1151 bundle |
| rocMLIR 路由 | `attention,~dot,~fused_dot` |
| 正式候选形状 | FP16，19x19，固定 batch 10，Transformer NHWC |

## 测试结果汇总

| 测试 | 精度/形状 | 覆盖 | 结果 |
|---|---|---|---|
| `runtests` | CPU/通用 | board、rules、SGF、hash、thread、symmetry 等基础逻辑 | 通过，`All tests passed` |
| `runnnbatchingtest` | FP16，19x19 buffer，batch 10 | 2856 个位置；7/8/13/14/17/19/19x10 棋盘；随机规则、输入参数和 symmetry；singleton 对 30 线程 batching | 通过；policy/value/score/ownership aggregate/ownership point 差异全部为 0 |
| `runnnbatchingtest` | FP32，19x19 buffer，batch 10 | 与上项相同 | 通过；五类差异全部为 0 |
| distributed 启动 gate | FP16 对 FP32，19x19 buffer | 19x19 与 rectangle quick datasets；unbatched/batched；policy/value/score/ownership | 通过，日志为 `Testing loaded net okay` |
| `testbackendreference` | FP16，19x19，batch 16 | 512 个 distributed reference positions；policy mixture、consensus、winrate、lead/score、short-term heads、ownership | 通过，`Backend reference test PASSED` |
| 官方 ROCm FP32 交叉参考 | MIGraphX FP32 batch 10 对官方 ROCm FP32 | 同一长棋谱 254 个位置及全部 policy 点 | 通过；win/score/policy 平方误差总和分别为 `8.47e-12`、`6.61e-09`、`2.11e-10` |
| `testgpuerror --quick` | FP16/FP32，13x13 buffer，batch 10 | 643 positions；unbatched/batched；全部主要输出 head | 通过；FP32 batching 全 0；FP16 winrate 99% `1.99752%`（`0.999x` gate） |
| `testgpuerror --quick` | FP16/FP32，10x14 buffer，batch 10 | 42 rectangle positions；unbatched/batched；全部主要输出 head | 通过；FP32 batching 全 0；FP16 winrate 99% `1.46387%`（`0.732x` gate） |
| `testgpuerror --quick` | FP16/FP32，9x9 buffer，batch 10 | 652 positions；unbatched/batched；全部主要输出 head | **FP16 失败**；winrate 99% `2.00766% > 2.0%`。FP32 batching 全 0，FP16 batching 前后也完全一致 |
| 官方 ROCm 9x9 对照 | FP16/FP32，9x9，batch 10 | 与上一项相同 | 通过；FP16 winrate 99% `0.38399%`（`0.192x` gate） |
| `runnnevalcanarytests` | FP16、FP32，19x19 buffer | 全部 8 个 symmetry，多种固定方形/矩形局面，policy/value/score/ownership 断言 | 两种精度均通过 |
| tiny-net sanity | 自动 FP16 | v9 conv tiny net、v11 Mish/NBT tiny nets | 每次 contribute 启动均通过 |
| local contribute | FP16 主 evaluator + FP32 gate | 模型下载、校验、20 路游戏、上传、服务端入库 | 通过；服务端入库 8 盘 |

## 真实 contribute 结果

本轮客户端日志：`katago_contribute_migraphx_local/kata1/logs/log20260902-063416-9F0CA59663D06DBE.log`。

- FP16 batch 10 主程序从 cache 加载。
- gfx11 FP32 attention fallback 的 batch 10 程序从 cache 加载。
- 19x19 与 rectangle distributed quick gate 完成，输出 `Testing loaded net okay`。
- 稳态统计：5313 moves / 1247.9 s = **4.3 moves/s**；491144 NN evals = **393.579951 eval/s**。
- 客户端日志确认 8 盘完成并上传，local server 的 `TrainingGame.objects.count()` 最终为 8。
- 已保存的 kata1 SGF 均为 `SZ[19]`；distributed evaluator 的源码和运行日志也都确认使用 19x19 NN buffer。

该 393.58 eval/s 是真实游戏阶段统计，不包含前面数分钟 FP32 自检导致的低均值；它与此前离线固定 batch 10 的约 398.83 eval/s 相符。

## 关键数值判断

### FP32 fallback 正确

gfx11 patch 只禁止 FP32 attention 建 rocMLIR fused group，FP32 保留普通 MIGraphX GPU lowering。以下三项共同验证 fallback：

1. FP32 full batching 在 2856 positions 上 singleton/batched 输出逐项相同。
2. distributed 的 FP32 evaluator 完成 19x19 和 rectangle startup gate。
3. 与官方 ROCm FP32 的 254-position 独立参考误差接近浮点舍入量级。

因此没有证据表明 fallback 只是“能运行但算错”。

### FP16 正式路径正确，但小 shape 存在边界

19x19 fixed batch 10 的 FP16 full batching 差异全部为 0，distributed gate、绝对 backend reference、8-symmetry canary 和真实游戏均通过。最新 patch 没有破坏 FP16 fused-attention 路径。

9x9 独立 buffer 的失败是真实且可重复的 MIGraphX FP16 数值问题。此前的“不是 batching 问题”结论需要收窄：singleton 和 batched 结果完全相同，足以排除 padding row 污染或跨 batch-row 计算，但这两者实际都运行静态 batch-10 程序，不能排除编译 batch shape 改变 rocMLIR 内核选择。真正的静态 batch-1 对照已加入回归脚本，等待下一次允许 GPU 测试时执行。

代码检查还发现，当前无参数 `migraphx::quantize_fp16` 在 MIGraphX 2.16 中等价于量化 `all` 算子，并不会像原注释所说保留 RMSNorm reduction 和 heads 为 FP32。TensorRT 会按 ONNX emitter 记录的节点名称对这些区域做 FP32 pinning，官方 ROCm 也对敏感 reduction/accumulation 使用 FP32；MIGraphX 的公开量化接口只能按算子类型筛选，不能直接复刻该逐节点策略。这是小 buffer 数值裕量不足的更直接代码风险。现阶段的安全修复是：Transformer 模型仅允许已完整验证的 19x19 buffer 默认使用 FP16，其他尺寸自动回退 FP32；后续再用 batch-1/10 与 rocMLIR-attention 开关的 2x2 测试定位后，决定是否实现或上游扩展真正的混合精度 pinning。

## 日志与证据

- `benchmark-results/20260902-migraphx-distributed-runtests.log`
- `benchmark-results/20260902-native-rocmlir-batching-fixed10-fp16-recheck.log`
- `benchmark-results/20260902-native-rocmlir-batching-fixed10-fp32.log`
- `benchmark-results/20260902-native-rocmlir-backendreference-current.log`
- `benchmark-results/20260902-migraphx-fp32-vs-rocm-fp32-manyposes.log`
- `benchmark-results/20260902-native-rocmlir-testgpuerror-9-quick.log`
- `benchmark-results/20260902-native-rocm-testgpuerror-9-quick.log`
- `benchmark-results/20260902-native-rocmlir-testgpuerror-13-quick.log`
- `benchmark-results/20260902-native-rocmlir-testgpuerror-10x14-quick.log`
- `benchmark-results/20260902-native-rocmlir-canary-all-sym-fp16.log`
- `benchmark-results/20260902-native-rocmlir-canary-all-sym-fp32.log`
- `katago_contribute_migraphx_local/kata1/logs/log20260902-063416-9F0CA59663D06DBE.log`

早期保存 `testgpuerror` 日志时使用了未开启 `pipefail` 的 `command | tee`。9x9 左侧 KataGo 实际返回 1，但外层最初观察到的是 `tee` 的 0。发现后，9x9、13x13、10x14 均已不经过 pipe 复跑并确认真实退出码；9x9 为 1，13x13 和 10x14 为 0。后续自动 gate 必须使用 `set -o pipefail` 或单独保存被测程序退出码。

## 尚未覆盖的风险

1. 本报告完整验证的是当前 tf3 发布网络，不是 `contrib/kata1/models` 中约 10 GB 的每一个历史网络。新网络或不同网络结构仍需单独 preflight。
2. KataGo 的 `runnnlayertests` 在 MIGraphX 构建上输出 `Tested 0 configurations`；MIGraphX 尚未接入直接 layer-test hooks，不能把该命令算作算子级覆盖。
3. 只在 gfx1151 和当前 MIGraphX/ROCm 组合上验证。换 AMD GPU、MIGraphX commit、ROCm/rocMLIR 版本或算子路由都必须重新跑 gate。
4. 固定 batch 10 的 19x19 路径已验证；此前 small buckets 2/4/6/8 均出现 correctness failure，不能重新启用。9x9/13x13 仍需用真正编译的 batch-1 对照确认静态 batch shape 是否影响误差。
5. 9x9 独立 FP16 buffer 当前不通过；13x13 的 99% gate 裕量也很小。

## 正式使用约束与后续 gate

当前 kata1 contribute 应固定：

```ini
nnMaxBatchSize = 10
migraphxBatchBuckets = false
migraphxUseFP16 = true
migraphxAllowFP16ForNon19x19 = false
migraphxTransformerNHWC = true
migraphxProgramCache = true
```

并固定：

```bash
MIGRAPHX_MLIR_USE_SPECIFIC_OPS='attention,~dot,~fused_dot'
```

运行约束：

- 仅把 FP16 结论用于 19x19 kata1 contribute。
- 非 19x19 Transformer NN buffer 保持 `migraphxAllowFP16ForNon19x19=false`（默认值），由 backend 自动使用 FP32。
- 保留 distributed 每次换网后的 FP16-vs-FP32 startup gate，不要为了缩短启动时间跳过。
- 新模型至少重跑 FP16/FP32 full batching、`testbackendreference`、全部 symmetry canary，以及 19/rectangle contribute startup gate。
- 任何改动 batch buckets、rocMLIR 路由、MIGraphX/ROCm 或 GPU 型号的实验，都必须把上述 correctness gate 放在性能比较之前。

