# MLIR 在 ROCm / MIGraphX 中的位置，以及对 KataGo 性能的影响

#ROCm #MIGraphX #MLIR #rocMLIR #KataGo #GPUCompiler #KernelFusion #InferenceOptimization

你这个报告里提到的 MLIR，准确说真正重要的是 **rocMLIR**。它不是又一个类似 rocBLAS/MIOpen 的计算库，而是一个**用于生成 GPU kernel 的编译器基础设施**。

先给最重要的判断：

> **值得继续尝试把 rocMLIR 打开。**
> 
> 对你现在这个 Transformer KataGo 场景，它很可能是 MIGraphX 后续性能优化中最重要的一步之一，特别是 Attention fusion；但我暂时不会预期“`MIGRAPHX_ENABLE_MLIR=ON` 后就直接从 150 nn/s 跳到官方 ROCm 的 325 nn/s”。  
> 它有机会显著缩小差距，但剩余差距还可能来自 residual/norm fusion、GEMM kernel 选择、batch/dynamic-shape、layout/materialization 等其它问题。

你的报告其实已经非常准确地定位到了这一点：当前 MIGraphX 2.16 是 `MIGRAPHX_ENABLE_MLIR=OFF`，因此不能走 rocMLIR 的 Attention fusion；同时你现有 ROCm 包虽然有 LLVM MLIR 库，却**缺少 rocMLIR 的 `rockCompiler`**。

---

## 1. MLIR 到底是什么？

MLIR 全称：

**Multi-Level Intermediate Representation**

它属于 LLVM 项目，但和传统的 LLVM IR 定位不完全一样。

LLVM IR 通常已经比较低层，比如：

```text
C/C++
 ↓
Clang
 ↓
LLVM IR
 ↓
AMD/NVIDIA/x86 backend
 ↓
Machine code
```

而 MLIR 的设计目标是：

> 在“神经网络计算图 → Tensor 运算 → 矩阵运算 → GPU tile → GPU ISA”这些不同抽象层次之间，都保留一种可优化的 IR。

它最大的特色是 **Dialect**。

例如可以有：

```text
Tensor-level IR
↓
linalg dialect
↓
GPU-specific dialect
↓
ROCDL dialect
↓
LLVM IR
↓
AMDGPU ISA
```

所以 MLIR 本身不是一个“高性能数学库”，更像：

> **一个可以构造领域专用编译器的 compiler framework。**

LLVM 官方也把 MLIR 定义为用于异构硬件、多层 IR 和领域专用编译器的基础设施。([MLIR](https://mlir.llvm.org/?utm_source=chatgpt.com "MLIR"))

---

## 2. 那 rocMLIR 又是什么？

这就进入 AMD 这一层了。

AMD 在 MLIR 基础上做了 **rocMLIR**，专门负责：

> 把 GEMM、Convolution、Attention 等高层计算，生成 AMD GPU 上高性能的 kernel。

官方 rocMLIR 当前明确支持：

- GEMM
    
- Convolution
    
- Attention
    
- GEMM + GEMM
    
- CONV + GEMM
    

而它的典型 lowering 路径就是：

```text
MIGraphX dialect
       ↓
TOSA / Linalg
       ↓
ROCm Rock dialect
       ↓
AMDGPU / ROCDL dialect
       ↓
LLVM AMDGPU backend
       ↓
HSACO
       ↓
AMD GPU
```

这基本就是你要理解的核心架构。AMD 自己对 rocMLIR 的描述也是这个 pipeline。([GitHub](https://github.com/rocm/rocmlir?utm_source=chatgpt.com "GitHub - ROCm/rocMLIR · GitHub"))

其中 **Rock dialect** 是 AMD 为高性能 GPU kernel 提供的 MLIR 层。

---

## 3. 它和 ROCm、MIGraphX 到底是什么关系？

可以把整个体系画成这样：

```text
                    ONNX / PyTorch
                         │
                         ▼
                    ┌──────────┐
                    │ MIGraphX │
                    │ Graph IR │
                    └────┬─────┘
                         │
          Graph optimization / fusion
                         │
          ┌──────────────┼───────────────┐
          │              │               │
          ▼              ▼               ▼
      rocBLAS        MIOpen / CK       rocMLIR
    hipBLASLt            │               │
          │              │          MLIR compiler
          │              │               │
          │              │        Rock / ROCDL
          │              │               │
          └──────────────┴───────┬───────┘
                                 ▼
                           AMD GPU kernels
                                 │
                                 ▼
                            ROCm runtime
                                 │
                                 ▼
                              GPU
```

因此：

#### ROCm

是最外层的大平台：

```text
ROCm
├── HIP runtime/compiler
├── LLVM/Clang
├── rocBLAS
├── hipBLASLt
├── MIOpen
├── CK
├── MIGraphX
├── rocMLIR
├── rocProfiler
└── ...
```

#### MIGraphX

更像：

> **神经网络 Graph Compiler + inference runtime**

它决定：

```text
这一串 op 能不能融合？
这个 GEMM 用什么实现？
这一段要不要交给 MLIR？
这一段调用 rocBLAS 还是 hipBLASLt？
```

MIGraphX 官方自己也把 kernel fusion 视作核心优化之一：把多个 operation 合成一个 kernel，从而减少 kernel launch 和中间结果的内存读写。([AMD ROCm](https://rocm.docs.amd.com/projects/AMDMIGraphX/en/develop/conceptual/deep-learning-compilation.html?utm_source=chatgpt.com "Deep learning compilation with MIGraphX — MIGraphX 2.17.0 documentation"))

#### rocMLIR

则更靠下：

> MIGraphX 发现一个适合融合/编译的区域以后，把它交给 rocMLIR，让 rocMLIR **生成专门针对该计算图和 GPU 的 kernel**。

---

## 4. 一个特别容易混淆的问题：你现在已经有 MLIR library，为什么还不行？

这正是报告里这一句的含义：

> ROCm bundle contains LLVM MLIR libraries but no rocMLIR `rockCompiler`.

因为：

```text
LLVM MLIR
```

只是通用 compiler framework。

你真正需要的是：

```text
rocMLIR
  └── rocMLIR::rockCompiler
```

MIGraphX 当前源码里实际上就是这么链接的：

```cmake
find_package(rocMLIR ...)
target_link_libraries(
    migraphx_gpu
    PRIVATE rocMLIR::rockCompiler
)
```

而且当前 MIGraphX develop 已经：

```cmake
MIGRAPHX_ENABLE_MLIR = ON
```

作为默认配置。([GitHub](https://github.com/ROCm/AMDMIGraphX/blob/develop/src/targets/gpu/CMakeLists.txt?utm_source=chatgpt.com "AMDMIGraphX/src/targets/gpu/CMakeLists.txt at develop · ROCm/AMDMIGraphX · GitHub"))

运行时同样反过来了：最新 MIGraphX 文档里的开关已经叫：

```text
MIGRAPHX_DISABLE_MLIR
```

默认是不禁用，也就是说：

> **新版本的设计意图已经是 rocMLIR 默认启用。**

([AMD ROCm](https://rocm.docs.amd.com/projects/AMDMIGraphX/en/develop/reference/MIGraphX-dev-env-vars.html?utm_source=chatgpt.com "MIGraphX environment variables — MIGraphX 2.17.0 documentation"))

这其实是一个很重要的信号：**MLIR 已经不是 AMD 在 MIGraphX 里的边缘实验功能，而正在变成主路径之一。**

---

## 5. 为什么这对你这个 KataGo Transformer 特别重要？

因为你测试的：

```text
tf3-b11c768
```

并不是一个“偶尔带 Attention”的模型。

它是：

- 11 个 nested bottleneck blocks
    
- 每个里面有 **3 个 Transformer blocks**
    
- 每个 Attention 12 heads
    

也就是大约：

```text
11 × 3 = 33 个 Transformer Attention block
33 × 12 = 396 attention heads
```

KataGo 官方架构说明也明确说明 tf3-b11c768 是 Transformer + nbt3，Attention 宽度为 $C/2$，FFN 使用 SwiGLU。([GitHub](https://github.com/lightvector/KataGo/blob/master/docs/NetworkArchitectures.md?utm_source=chatgpt.com "KataGo/docs/NetworkArchitectures.md at master · lightvector/KataGo · GitHub"))

所以：

> **Attention kernel 的效率在这个模型里绝不是边角问题。**

KataGo 自己甚至专门提醒：这些 Transformer 模型在**没有高效 self-attention 实现的 backend 上性能会比较差**。([GitHub](https://github.com/lightvector/KataGo/blob/master/docs/NetworkArchitectures.md?utm_source=chatgpt.com "KataGo/docs/NetworkArchitectures.md at master · lightvector/KataGo · GitHub"))

这与你现在观察到的结果非常一致。

---

## 6. rocMLIR 对 Attention 能做什么？

普通实现可能是：

```text
Q × Kᵀ
   ↓
scale
   ↓
mask / bias
   ↓
softmax
   ↓
× V
   ↓
output
```

如果每一步分别执行：

```text
Kernel 1: GEMM
 ↓ 写显存

Kernel 2: scale
 ↓ 读/写显存

Kernel 3: reduce
 ↓ 读/写显存

Kernel 4: exp
 ↓

Kernel 5: normalize
 ↓

Kernel 6: GEMM
```

问题不仅是 GPU FLOPS。

大量成本在：

```text
kernel launch
+
global memory round-trip
+
temporary tensor
+
layout conversion
```

而 rocMLIR 可以把它识别为类似：

```text
GEMM
   ↓
softmax/reduce/elementwise
   ↓
GEMM
```

然后直接生成：

```text
┌───────────────────────────┐
│    Fused Attention Kernel │
│                           │
│ QK → softmax → V          │
│ LDS / registers           │
│ WMMA/MFMA                 │
└───────────────────────────┘
```

AMD 从几年前就在 rocMLIR 里做 GEMM-SOFTMAX-GEMM Attention fusion，现在还持续在改 Attention pipelining、GQA、split-KV 等。([GitHub](https://github.com/ROCm/rocMLIR/discussions/1076?utm_source=chatgpt.com "[RFC] GEMM-SOFTMAX-GEMM fusion · ROCm rocMLIR · Discussion #1076 · GitHub"))

MIGraphX changelog 也明确记录过：

> MLIR Attention kernels 已经成为部分 AMD GPU 上的默认 Attention 实现，并持续扩大适用范围。

([GitHub](https://github.com/ROCm/AMDMIGraphX/blob/develop/CHANGELOG.md?utm_source=chatgpt.com "AMDMIGraphX/CHANGELOG.md at develop · ROCm/AMDMIGraphX · GitHub"))

---

## 7. 对你的 `gfx1151 / Radeon 8060S` 又特别有意义

如果你的目标仍然是那台 Radeon 8060S / `gfx1151`，这里还有一层原因。

gfx1151 属于 RDNA 3.5，矩阵加速路径主要是：

```text
WMMA
```

而不是 MI300/CDNA 那套 MFMA。

rocMLIR 会根据目标 GPU architecture 来选择 MFMA/WMMA，当前明确支持 gfx11xx/gfx12xx 等 RDNA GPU。([GitHub](https://github.com/rocm/rocmlir?utm_source=chatgpt.com "GitHub - ROCm/rocMLIR · GitHub"))

所以理想情况下：

```text
KataGo Attention
       ↓
MIGraphX pattern recognition
       ↓
rocMLIR
       ↓
Rock
       ↓
WMMA-aware tiling
       ↓
v_wmma_* / AMDGPU ISA
```

而不是一堆相互独立的普通 HIP kernel。

这里也要注意：**rocMLIR 不等于 rocWMMA library**。rocMLIR 是 compiler/codegen 路径，可以经过 ROCDL/LLVM 生成 WMMA 指令，并不是简单调用一个 `rocWMMA` C++ 模板库。

---

## 8. 那到底能提升多少？结合你现在的数据来看

目前你已经把 layout 和 batch bucket 优化过一轮。

Raw NN：

```text
Official ROCm NHWC : 332.77 nn/s
MIGraphX NHWC      : 183.75 nn/s
```

也就是说 MIGraphX 已经从 layout 获得了约 **21%** 的提升，但依然只有官方 backend 的 **54–55%**。

Search benchmark 更明显：

```text
Official ROCm : 324.62 nn/s
MIGraphX      : 151.75 nn/s
```

最终只有官方 backend 的 **46.7%**。

所以当前问题已经不太像：

```text
search threads
batch bucket
layout
```

这种外围参数问题。

而更像：

```text
kernel quality
+
fusion coverage
+
memory traffic
+
GEMM/Attention implementation
```

这也是为什么你的报告最后把矛头指向 MLIR/CK fusion，我认为这个判断是合理的。

---

### 我对性能的预期分三档

#### 情况 A：只是成功编译 rocMLIR，但 KataGo graph 没有很好地匹配 fusion

可能：

```text
183 nn/s → 差不多还是 180~190
```

甚至只是：

- 编译时间更长
    
- 第一次启动 tuning 更慢
    

这种情况完全有可能。

MLIR 本身不会魔法般提高性能。

---

#### 情况 B：Attention fusion 成功命中

这时我会期待出现**明显的两位数百分比提升**。

因为 33 个 Transformer block 都可以从：

```text
多个 kernel + intermediate tensors
```

变成更少的 fused kernels。

对于这种模型，这不会只是 2%、3% 的边际变化。

---

#### 情况 C：Attention + GEMM + residual/norm/pointwise 都达到比较好的 fusion coverage

这才有可能真正逼近：

```text
MIGraphX
151~184 nn/s
      ↓
200+
      ↓
250+
      ↓
接近 300+
```

但最后这一段不能现在就保证。

因为你的报告已经指出：

> 官方 ROCm backend 不只是有 fused attention，它还有 **fused residual-add/pre-norm**。

也就是说即使 rocMLIR Attention 搞定：

```text
MIGraphX
   Attention ✅

但
   residual + RMSNorm ?
   SwiGLU ?
   1x1 projection ?
   GEMM provider ?
   reshape/layout ?
```

这些仍然可能留下差距。

---

## 9. 所以我会把你现在的性能差距拆成这样

我目前比较倾向于下面这个模型：

```text
                    ~2.0x gap
                       │
          ┌────────────┼────────────┐
          │            │            │
          ▼            ▼            ▼
    Attention       Fusion       Kernel selection
      fusion      coverage       / GEMM quality
          │            │            │
       rocMLIR     MLIR/CK       hipBLASLt/CK
          │
          ▼
    很可能是最大项之一
```

而你之前做的：

```text
NCHW → NHWC
batch ladder
```

属于：

```text
graph/layout/scheduling 层
```

这部分你其实已经优化得差不多了。

下一阶段进入的就是：

> **compiler/kernel 层。**

所以报告最后说：

> “requires a deeper runtime/backend change, not another KataGo search-thread setting”

我赞同这个判断。

---

## 10. 我建议下一步不要直接“全量 MLIR”，而是做一个很干净的 A/B

最有价值的是编出真正带：

```text
rocMLIR::rockCompiler
```

的 MIGraphX，然后保持其余东西全部不变：

```text
A:
MIGRAPHX_DISABLE_MLIR=1

B:
MIGRAPHX_DISABLE_MLIR=0
```

然后继续跑你现成的：

```text
benchmarknn
batch 10
batch 20
```

以及：

```text
20 search threads
max batch 20
400 visits
```

同时打开：

```bash
MIGRAPHX_TRACE_MLIR=2
```

以及：

```bash
MIGRAPHX_MLIR_DUMP=/tmp/migraphx-mlir
```

最新 MIGraphX 正式支持这些调试变量，可以直接查看到底有哪些 graph 被 offload 给 rocMLIR。([AMD ROCm](https://rocm.docs.amd.com/projects/AMDMIGraphX/en/develop/reference/MIGraphX-dev-env-vars.html?utm_source=chatgpt.com "MIGraphX environment variables — MIGraphX 2.17.0 documentation"))

真正最关键的不是先看最终 nn/s，而是确认：

```text
KataGo Attention
       ↓
有没有被识别？
       ↓
有没有进入 rocMLIR？
       ↓
生成了几个 kernel？
       ↓
是否用到 WMMA？
       ↓
GEMM-softmax-GEMM 是否真的 fusion？
```

---

### 最终可以这样理解

```text
MLIR
│
│  LLVM 的多层编译器框架
│
└── rocMLIR
     │
     │ AMD 针对 GPU kernel 的 MLIR compiler
     │
     ├── GEMM
     ├── Conv
     ├── Attention
     └── Fusion
            │
            ▼
        Rock dialect
            │
            ▼
       ROCDL / AMDGPU
            │
            ▼
       LLVM AMDGPU
            │
            ▼
          HSACO
            │
            ▼
          GPU
```

而：

```text
MIGraphX
```

站在 rocMLIR **上面**，负责决定“哪些模型子图值得送进去”。

因此对你这个问题，**MLIR 的意义不是“更换 ROCm 后端”，而是让 MIGraphX 获得一个更强的 AMD GPU 专用 fused-kernel compiler。**

而且值得注意的是，当前 2026 年 8 月的 MIGraphX develop 已经默认启用 rocMLIR；ROCm 新的打包体系甚至开始把 rocMLIR 直接并入 MIGraphX，而不是继续把它当成完全独立的外围组件。([AMD ROCm](https://rocm.docs.amd.com/projects/AMDMIGraphX/en/develop/reference/MIGraphX-dev-env-vars.html?utm_source=chatgpt.com "MIGraphX environment variables — MIGraphX 2.17.0 documentation"))

**所以从你的 KataGo 这条线来说，我认为下一步优先级应该是：先把带 `rockCompiler` 的 MIGraphX 构建出来并确认 Attention fusion 真正命中，再去研究其它微调。** 如果这一项打开后仍然只能从 ~184 提升到比如 ~210–230，那么下一阶段才值得逐 kernel 对照官方 ROCm backend，找 `residual/RMSNorm/SwiGLU/GEMM` 的剩余差距。

---

# 优化后的总结
• 已完成 rocMLIR 集成并提交为 c03618f9；未启动 server 或 contribute。

  当前 MIGraphX 已是官方最新发布的 ROCm 7.14 / 2.16；无需升级版本。官方 releases (https://github.com/ROCm/AMDMIGraphX/releases)

  rocMLIR 已以匹配 MIGraphX 2.16 的 API-5 commit 构建并启用。它是可行的，但需要独立源码构建；rocMLIR 本身正是供 MIGraphX 使用的 rockCompiler 静态库。rocMLIR README (https://github.com/ROCm/rocMLIR#readme)

  稳定微基准（同模型、FP16、NHWC、两轮交错）：

   测试                     官方 ROCm    MIGraphX + rocMLIR      差异
  ━━━━━━━━━━━━━━━━━━━━━  ━━━━━━━━━━━━━  ━━━━━━━━━━━━━━━━━━━━  ━━━━━━━━
   batch 10               330.58 nn/s           340.24 nn/s     +2.9%
  ─────────────────────  ─────────────  ────────────────────  ────────
   batch 20               314.07 nn/s           296.91 nn/s     -5.5%
  ─────────────────────  ─────────────  ────────────────────  ────────
   20 搜索线程 nn eval    318.61 nn/s           275.81 nn/s    -13.4%
  ─────────────────────  ─────────────  ────────────────────  ────────
   20 搜索线程 visits        273.11/s              237.54/s    -13.0%

  相对原无 MLIR MIGraphX 的 20-thread 151.75 nn/s，当前达到 275.81 nn/s，提升约 82%。最终推荐 gfx1151 policy：

  MIGRAPHX_MLIR_USE_SPECIFIC_OPS='attention,~dot,~fused_dot'

  即 rocMLIR 负责 attention 与卷积，hipBLAS 保留 dot。纯“仅 attention、原生卷积”会触发 WSL/MIOpen 的零耗时选核错误；该推荐策略避开了它。MIOpen 的 find/tuning 行为可由其环境变量控制，但此处 FAST 也无法修复该
  Find2 路径。MIOpen 环境变量文档 (https://rocm.docs.amd.com/projects/MIOpen/en/latest/reference/env_variables.html)

  验证：

  - 最终策略的 runnnbatchingtest 通过：2,856 rows / 1,504 batches。
  - 新二进制：cpp/build-migraphx-mlir/katago、cpp/build-migraphx-mlir-distributed/katago。
  - 可复现构建脚本：tools/build-migraphx-rocmlir.sh
  - 后续手动启动本地 contribute 的包装脚本：tools/run-migraphx-rocmlir-contribute-local.sh
  - 原始微基准：benchmark-results/20260831-rocmlir-attention-no-dot/results.tsv，搜索日志：benchmark-results/20260831-rocmlir-attention-no-dot/search-20threads.log。

  注意：新二进制当前报告 revision 为 d2c069f...-migraphx。若本地 server 仍只白名单 92ee95...，启动前需将这个 revision 加入白名单；我没有修改 server 或启动 contribute。

# 后续优化方向
• 总体方向是对的，但“约 2× gap”已经不是当前状态了。

  当前优化后的贡献式搜索结果是 MIGraphX+rocMLIR 275.81 nn/s，官方 ROCm 318.61 nn/s，差约 13.4%；此前约 2× 的差距主要已经被 NHWC、batch bucket 和 rocMLIR 策略消掉了。

  尤其要修正一点：attention 很重要，但现有数据不能证明它是唯一最大项。batch 10 的 A/B 显示：

   策略                                           batch 10
  ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━  ━━━━━━━━━━━━
   默认 rocMLIR 路径                            129.6 nn/s
  ───────────────────────────────────────────  ────────────
   启用 rocMLIR attention                         179 nn/s
  ───────────────────────────────────────────  ────────────
   attention + 保留 hipBLAS GEMM（当前策略）    340.2 nn/s

  所以 attention fusion 确实有效，但在这个 shape 上，避免 rocMLIR 的 dot/GEMM、改由 hipBLAS/hipBLASLt 执行带来的增益更大。当前策略已经覆盖了这两项：attention,~dot,~fused_dot。

  我会这样排优先级：

  1. 按实际 batch shape 调 kernel selection：最高优先级，预期 3–10%

     当前 contribute 的平均实际 batch 约 11.25，且 batch 上限 20 时会使用 10/12/16/20 四个静态 shape。我们只严谨测过 10 和 20；而 batch 10 已小胜 ROCm，batch 20 却落后约 5.5%。下一步应先补齐 8/10/12/16/20 的
     microbenchmark，并针对 12、16 调整 rocMLIR/hipBLAS 的算子路由。这最可能填补当前剩余差距。

  2. fusion coverage：值得看，通常预期 0–8%，发现大断点时才可能更高

     不应该凭感觉直接扩展 rocMLIR 覆盖范围。先 profile，看 attention 前后是否仍有大量小 kernel、layout transpose、reshape/copy 或未融合的逐元素链；若有，再尝试扩展 fusion。若图已经基本被 attention/conv/GEMM 覆
     盖，收益会很小。

  3. exhaustive tuning / 算法选择：低代码量，预期 0–5%，值得做

     它可能为 12/16/20 选到更好的 kernel，但增加首次编译时间和缓存体积。适合作为实验项，而不是默认立即开启。

  4. 引入或手工接入 CK：暂不建议直接做

     CK 不是一个给 MIGraphX “打开就更快”的通用开关；这通常会变成运行时分区、算子实现、布局和正确性维护的后端工程。只有 profiler 证明某个核心算子长期落在明显较差的实现上，才值得做，预期不应先假设有 2×。

  因此，“下一阶段是 compiler/kernel 层，而不是再调搜索线程”这个判断我赞同；但最实际的目标不是重做 attention，而是先定位 batch 12/16/20 的具体慢 kernel。以当前 13.4% 差距看，合理预期是通过 shape-specific
  kernel/fusion 优化逼近 ROCm，不能预期再获得数量级提升。

# 后续优化方向2
• 这轮没有确认到“默认推理路径变快”的代码优化，主要是把后续优化的实验基础修正了。

  做了两项工程优化：

  - 缓存 key 纳入 rocMLIR 算子策略和 GEMM/CK 调优环境变量，防止切换策略时误用旧 .mxr。
  - microbenchmark 默认改用逐 iteration median，并保留 wall throughput，降低 WSL 调度、变频和偶发停顿对结论的干扰。

  它们提升的是正确性、可复现性和调优效率，不是直接提升 nn/s。本轮唯一的“看起来提升”来自停止了我遗留的后台编译 benchmark；此前 batch 12 的 156.9 nn/s 因 GPU 被该进程干扰而无效。清理后 batch 12 约 317–330 nn/s，
  与 ROCm 的约 311 nn/s 接近或略高，但这不能算新代码带来的性能提升。

  后续建议按优先级：

  1. 先重跑干净的完整 shape 曲线：8/10/12/16/20，每点至少 3 次，使用新脚本的 median 指标。先确认真实短板究竟在哪个 batch，而不是沿用受干扰的 16/20 数据。
  2. 再跑一次不连接服务器的 20 线程搜索 workload，确认端到端 nnEvals/s。这比 raw batch 更接近 contribute。
  3. 若仍落后，再做小范围算子路由 A/B：
      - 当前 attention,~dot,~fused_dot 仍是首选；
      - 已知让 rocMLIR 接管 GEMM 会变慢；
      - HIP_GEMM_TUNING 可试，但首次预调优超过两分钟，适合离线预热，不适合默认启动。

  4. 单独 A/B librocdxg 1.1 与专用 1.2.1 shim 的库顺序。它更可能改善 WSL 互操作稳定性，吞吐收益未知，必须用同一套基准验证。
  5. 不再投入时间调 rocprofv3 参数：WSL/dxg 不支持 kernel trace。若需要更深分析，用 GPUView 看队列空洞；逐 kernel 分析需原生 Linux 或 Windows 原生 ROCm + RGP。

  结论：当前没有可信证据表明仍存在“2× compiler/kernel gap”。下一步应先用修正后的基准重新建立干净基线，再决定是否值得做更深的后端改造。

# 原生 Ubuntu 24.04 进展（2026-09-02）

WSL 阶段关于 kernel profiling 的限制已经解除。本轮在原生 Ubuntu 24.04、Radeon 8060S（gfx1151）上，使用官方 KataGo ROCm 7.14 bundle 和与之匹配的 rocprofv3 1.3.2 完成了真实 GPU trace。

## 环境与恢复状态

- 官方 ROCm KataGo：`../katago_1.18.1/katago-1.18.1-rocm7.14.0/katago`。
- 当前 MIGraphX KataGo：`cpp/build-migraphx-native/katago`，revision `a248ee052cf30e90cee0d1ccfdeca2216ca8c3aa`。
- native distributed build：`cpp/build-migraphx-native-distributed/katago`，已确认包含 contribute 支持，但未启动。
- MIGraphX/rocMLIR 安装与源码已从 `/mnt/wsl/tmp` 恢复到 `/home/user/tmp`；主安装为 `/home/user/tmp/katago-migraphx-install-mlir`。
- 已安装原生构建依赖：Ninja、protobuf compiler/devel、libzip devel。
- 推荐算子路由仍为 `MIGRAPHX_MLIR_USE_SPECIFIC_OPS=attention,~dot,~fused_dot`。
- 用户给出的正式 contribute 长窗口参考为 345.072135 nn eval/s；它与下述固定 SGF 离线 workload 不完全等价，不能直接混为同一个统计量。

## 原生 raw NN 基线

三次重复、交错运行的 wall throughput 均值：

| batch | 官方 ROCm | MIGraphX + rocMLIR | MIGraphX 差异 |
|---:|---:|---:|---:|
| 8 | 365.58 | 419.53 | +14.8% |
| 10 | 359.14 | 413.26 | +15.1% |
| 12 | 339.66 | 399.91 | +17.7% |
| 16 | 351.77 | 369.94 | +5.2% |
| 20 | 333.69 | 344.93 | +3.4% |

原始结果：`benchmark-results/20260902-native-rocmlir-baseline/results.tsv`。

## 找到端到端短板：maxBatch=20 的双峰 batch 分布

原配置 `{10,12,16,20}` 下，相同 20 线程 / 1000 visits / 10 positions 搜索：

- MIGraphX：248.13 nn eval/s。
- 官方 ROCm：单次旧对照 307.81 nn eval/s。

rocprofv3 说明 MIGraphX 每 batch 约 499 个 kernel、39.15 ms GPU kernel time；官方 ROCm 约 393 个 kernel、29.37 ms。主要问题不是 raw kernel 慢，而是搜索请求呈双峰：大量接近满 batch，同时又有大量 1-row 请求。静态 bucket 把后者 padding 到 10。

旧 trace 中实际 1747 rows 被执行成 2726 padded rows，额外计算约 56%。对应 trace：

- `benchmark-results/20260902-profile-mgx-search`
- `benchmark-results/20260902-profile-rocm-search`

## 被否决的方案：增加小 batch bucket

实验梯子 `{1,2,4,6,8,10,12,14,16,18,20}` 把 padding 从约 56% 降至约 3.5%，每 batch GPU kernel time 从约 39.15 ms 降到 27.79 ms。三次搜索均值 326.07 nn eval/s，对同期普通 ROCm 三次均值 316.63 高约 3.0%。

但它不满足现有 FP16 batching 一致性测试：2856 项中 policy/value/score 分别 20/15/14 次越阈，ownership aggregate 122 次越阈；ownership 单点最大差 0.0533。单独尝试 small bucket 2/4/6/8 也全部失败，而最小 bucket 10 完整通过。因此所有小 bucket 实验代码均已移除，不能把这个性能数字当成可发布结果。

## 最终可用方案：单一静态 batch=10

配置：

```ini
numSearchThreads = 20
nnMaxBatchSize = 10
migraphxBatchBuckets = false
migraphxUseFP16 = true
migraphxTransformerNHWC = true
migraphxProgramCache = true
```

环境：

```bash
MIGRAPHX_MLIR_USE_SPECIFIC_OPS='attention,~dot,~fused_dot'
```

该配置只加载 batch 10 一个静态程序。20 个搜索线程能够稳定聚合到接近满 batch，而不是在 maxBatch=20 下产生大量 singleton；三次的 avgBatchSize 均约 9.79。

distributed contribute 现已真正接受 `nnMaxBatchSize` 配置，不再在 `SETUP_FOR_DISTRIBUTED` 下忽略它。MIGraphX 在 `migraphxBatchBuckets=false` 时也会报告 fixed-shape policy：若没有显式配置 cap，20 个并发游戏 / 单 GPU 会由通用的每设备双批次公式自动推导为 batch 10；显式配置仍优先。因此本地模板中的 `nnMaxBatchSize=10` 既是可见的保护上限，也是当前 gfx1151 实测的最优静态形状。

修改后的普通版和 distributed 版均已成功构建，基础 `runtests` 全部通过。另用不含 `nnMaxBatchSize` 的配置做了 20 threads / 1 position 短 GPU smoke，日志只加载 `batch size 10`，验证 fixed-shape 自动推导路径生效；该 smoke 未连接 contribution server。contribute 加载模型时也会显式记录最终 evaluator max batch，便于后续本地服务实测核对 cap。

相同 fixed batch cap=10 公平对照（20 threads / 1000 visits / 10 positions）：

| backend | 三次 nn eval/s | 均值 |
|---|---|---:|
| MIGraphX + rocMLIR | 402.84, 399.60, 394.05 | 398.83 |
| 官方 ROCm | 342.59, 345.69, 350.60 | 346.29 |

MIGraphX 端到端均值领先约 15.2%，与 raw batch10 的 15.1% 优势一致。完整 FP16 `runnnbatchingtest` 通过：2856 rows，policy/value/score/ownership 差异全部为 0。

可复现脚本 `tools/migraphx-contribute-benchmark.sh` 已默认使用这一配置；本地配置、模板和 `tools/run-migraphx-rocmlir-contribute-local.sh` 也已准备好 fixed batch=10，但未启动。关键日志：

- `benchmark-results/20260902-native-rocmlir-search20-fixed10*.log`
- `benchmark-results/20260902-native-rocm-search20-fixed10-repeat*.log`
- `benchmark-results/20260902-native-rocmlir-batching-fixed10.log`

## ROCm 10 / ROCm CLI / AMD Skills / Hyperloom 调研结论

- ROCm 10 Core SDK 于 2026-08-26 发布，core 层支持 Ubuntu 24.04.4 与 gfx1151；但 MIGraphX 2.17 官方 GPU 支持列表仍不含 gfx1151。当前目标应继续固定在已验证的 ROCm 7.14 bundle，不混用 runtime/profiler，ROCm 10 只作为单独 A/B 分支。
- rocprofv3 与 rocprof-compute 对当前目的直接有用；本轮已经用匹配 7.14 的 rocprofv3 找到了 padding 根因。后续可用 rocprof-compute 3.8 做 gfx1151 roofline/WMMA 分析。
- ROCm CLI 适合记录环境快照、创建隔离 runtime，不能替代 profiler 或自动调优器。
- AMD Skills 目前没有成熟的 KataGo/MIGraphX 自动优化 skill，可借鉴工作流，但不会自动解决 graph/kernel 选择。
- Hyperloom/Magpie/GEAK 目前主要验证于 MI300X/MI325X/MI355X 和 LLM kernel，不能作为 gfx1151 KataGo 的主线；可借鉴“生成候选—编译—基准—正确性 gate”的循环。

## 下一步

1. 在本地 `katago-server` 的 revision whitelist 加入本次干净提交后，用上述 fixed batch=10 配置跑真实 contribute，至少观察数分钟稳定窗口；不要自动连接服务器。
2. 若真实 contribute 也稳定领先，再决定是否把这一配置作为长期默认并提交相关脚本改动。
3. 后续 profiler 优先看 batch10 内部剩余约 500 kernel/forward 的 fusion 机会；当前已经超过 ROCm，任何进一步优化都必须保留完整 FP16 correctness gate。

## 原生 distributed 启动修复（2026-09-02）

真实 contribute 还会创建一个 FP32 evaluator 校验主 FP16 evaluator。gfx1151 上原来的
`MIGRAPHX_MLIR_USE_SPECIFIC_OPS=attention,~dot,~fused_dot` 会把 FP32 attention 也送入
rocMLIR，但 rocMLIR 对该 shape 明确返回 `No solutions provided ... -t f32`，因此主 FP16
batch=10 已加载成功后，第二个 evaluator 会以泛化的 `Failed to call function` 退出。

`tools/patches/migraphx-gfx11-fp32-attention-fallback.patch` 把限制放在 attention group
创建之前：gfx11 只对 FP16 建 rocMLIR attention group，FP32 保留原组件图并走 MIGraphX
普通 GPU lowering。这样同一进程仍可让主 FP16 使用 fused attention，而 FP32 校验器无需
修改进程级环境变量。验证结果：

- FP32 batch=1 与 batch=10 均完成编译和 forward；batch=10 为 35.21 nn eval/s，足够启动校验。
- FP16 batch=10 仍加载原 fused 程序，回归为 415.88 nn eval/s。
- rocMLIR 构建脚本会自动应用该 patch，并显式构建包含此 pass 的 `migraphx_gpu` target。

## 2026-09-02 晚：干净基线重测与归因修正（重要）

### 官方基线此前被污染

上午记录的"官方 ROCm 346.29 nn/s"几乎可以确定是在 GPU 共享下测得：官方 contribute 进程
04:30 重启并持续计算，而官方基线测于 06:30–07:00。晚间 GPU 独占、同条件交错重测（20 线程 /
1000 visits / 10 positions / cap 10，同一 benchmark 命令）：

| 配置 | nn eval/s | 相对官方 stock |
|---|---:|---:|
| 官方 1.18.1 发布二进制（stock） | 421.6（3 次）/ 423.1（2 次复测） | 基准 |
| 官方 + 全图 FP16 norm/RoPE 内核实验 | 416.7（3 次） | -1.2% |
| MIGraphX all（当前默认） | 399.6（3 次）/ 401.8（2 次复测） | **-5.3%** |
| MIGraphX mixed（convolution,dot） | 288.0（3 次） | -32% |

结论：干净同条件对比下官方引擎比当前 MIGraphX 构建快约 5%。此前"MIGraphX +15%"不成立；
阶梯内部结论（rocMLIR attention 融合使 MIGraphX 翻倍）为同时同条件 A/B，仍然有效。
教训与规则：今后所有基准必须确认 GPU 独占（`rocm-smi --showpidgpus` 查无其他进程）并交错
A/B 后才可记录。

### 全图 FP16 不是可移植的性能来源

在 1.18.1 worktree（`../KataGo-rocm-fp16exp`，基线 92ee95c0）把 transformer 热路径 float
内部数学改为 half（fused residual+RMSNorm 标量/向量化、spatialRMSNorm sum/apply、RoPE）：
19x19 gate 裕量 0.221x（原 0.194x），性能 416.7，无收益。与官方源码
`cudaandrocmbackend.inc` 中对 FP16-compute GEMM 的历史注释一致：这些 kernel 带宽瓶颈，
FP32 计算近乎免费。MIGraphX 的全图量化不是它接近官方的原因，反而是其正确性裕量紧张的
原因（19x19 裕量 0.872x vs 官方 0.194x）。

### MIGraphX 侧混合精度实验（convolution,dot）

`migraphxFP16QuantizeOps` 配置（默认 all 不变现状）允许按算子类型量化。mixed 模式：
9x9/13x13/19x19 testgpuerror 全部大幅通过（0.657x/0.436x/0.370x），2856 位 batching 与
全对称 canary 通过，坐实"全图量化是小棋盘超限根因"；但性能 288（-28%），比官方慢 17%，
不具实用性。中间方案（+mul,add,softmax,exp 等）9x9 = 1.14x 反而更差，被否。

### 真实 contribute 差距的直接 A/B（最终定案）

官方 contribute 当日全天实测 326–342 nn/s，而同二进制 benchmark 可达 423：基准测试与真实
对局不是同一种负载（固定 10 个局面 NN cache 命中率极高、密集满 batch；真实对局局面唯一、
请求更碎），二者不能互相预测。真实 contribute 的三方直接对照（同 server、同模型、20 局、
GPU 独占、reportPerformanceEvery=120，取启动窗口后的稳态）：

| 客户端 | 稳态 nn eval/s | 相对官方 stock |
|---|---:|---:|
| 官方 stock（maxBatch 自动推导） | ~335（全天 326–342） | 基准 |
| 官方 + batch-cap 回 port（cap=10） | ~343.8（343.5/343.7/344.1/343.9） | +2.7% |
| MIGraphX all + cap（当前构建） | ~400（401.9/401.1/399.5/397.0） | **+19%** |

cap 回 port 对官方只有 +2.7%，"cap 是领先主因"的假设不成立——官方 ROCm 后端是 Dynamic
策略、按实际行数启动 kernel，本就没有静态 padding 浪费；"+56% padding"是 MIGraphX 静态
程序特有的病理。真实 contribute 的 MIGraphX 领先来自引擎路径本身（rocMLIR fused attention、
NHWC 主干、静态 batch-10 + program cache 的组合），对真实对局的碎片化请求模式更友好。

注意基准结论与真实结论方向相反（benchmark：官方 423 > MIGraphX 402；真实 contribute：
MIGraphX 400 > 官方+cap 344），以真实 contribute 为准作为 contribute 场景的最终依据；
benchmark 只用于引擎内部的受控 A/B。

### cap 2x2 交叉复测与 -fixed-batch-size 敏感性（2026-09-02 深夜补充）

复盘发现此前缺失"官方无 cap"的干净对照，补 2x2（同条件交错 2 轮，均不带
`-fixed-batch-size` benchmark 旗标；no-cap 即自动推导 maxBatch=20）：

| 配置 | no-cap | cap=10 | cap 收益 |
|---|---:|---:|---:|
| 官方 ROCm | 388.4 / 371.7（380.0） | 393.8 / 373.4（383.6） | **+0.9%（噪声级）** |
| MIGraphX（bucket 阶梯 vs 静态 10） | 263.7 / 299.4（281.6） | 400.2 / 394.8（397.5） | **+41%** |

结论修正：**cap 从来只对 MIGraphX 重要**（静态程序 padding 病理），对官方 Dynamic 后端
在 benchmark 里也只有噪声级影响——上午"官方 307.81→346.29（+12.5%）"是污染条件下的
测量伪象，cap 对官方在 benchmark 和真实 contribute（+2.7%）里都不是杠杆。

另发现 benchmark 旗标 `-fixed-batch-size 10` 本身使官方数字虚高约 10%（带旗标 422.9
vs 不带 383.6；MIGraphX 仅 -1%，397.5 vs 402）：它强制基准以固定 batch 提交请求，对
官方Dynamic 后端的评测吞吐有利。上午官方 307→346→423 的巨大散布主要来自 三者叠加：
GPU 共享污染、单次运行无重复、harness 旗标不一致。

去掉该旗标后，benchmark 排名与真实 contribute 一致：MIGraphX 397.5 > 官方 383.6
（+3.6%），方向与真实对局（+16%）相同、幅度较小。全部结论以真实 contribute 为最终权威：
官方 ~335（stock）/ ~344（+cap），MIGraphX ~400。

## 跨网络裕量实测与纠错机制验证（2026-09-03）

### 0.872x 的计算方式（testgpuerror 机制确认）

同一网络建两个 evaluator（当前配置 FP16 vs FP32 参照，同后端同 batch），对编译进二进制的
19x19 自对弈局面集逐局面计算 9 项误差指标（winrate/lead/scoreMean/scoreStdev/topPolicyDelta/
policyKLDiv/stWL/stSc/ownership），每项排序后取 99% 分位与最大值对照限值（99% 组 winrate 2.0%，
max 组 5.0% 等），全体指标×分组里最差的 误差/限值 比值即 "closest margin"。1x 顶格仍算通过。
quick 模式 = 固定种子 30% 子采样（669/2247 局面，确定性可复现）。

### 跨网络 quick 测试（batch 10，MIGraphX vs 官方 ROCm 1.18.1）

模型取自官方 contribute 目录（~/devel/projects/katago_1.18.1/contrib/kata1/models），两二进制
同协议（quick、batch 10、19x19、FP16 生产配置）：

| 网络 | MIGraphX 99% / 最差 max | 官方 ROCm 99% / 最差 max | 倍差 |
|---|---|---|---:|
| kata1-tf3-b11c768-s11001M（当前用） | 0.872x / 0.751x | 0.194x / 0.227x | 4.5x |
| kata1-tf3-b11c768-s11341M（服务器最新下发） | **1.02x** / 0.874x（FAIL） | 0.219x / 0.157x | 4.7x |
| kata1-b28c512nbt-s8566598912 | 0.372x / 0.188x | 0.0812x / 0.0497x | 4.6x |
| kata1-b18c384nbt-s6706197504 | 0.366x / 0.267x | 0.0888x / 0.093x | 4.1x |
| kata1-b60c320-s7060499712（CNN） | 0.143x / 0.082x | 0.117x / 0.0683x | 1.2x |
| FP32（各网络） | 0x | 0x（batched ≤0.0004x） | — |

追加口径：s11341M 全量 2247 局面 = 0.969x（99% 组）/ **0.993x（max 组，winrate max 4.97% vs
限 5.0%）**，通过但裕量耗尽。早期记录的 quick batch6 = 0.883x 不是生产静态 batch-10 的
判定数值；后续端到端复验确认 contribute 虽以 cap6 分组，实际 forward 仍补到 batch 10，因而
以 quick batch-10 的 1.02x 触发回退。结论：**裕量是逐网络性质，且随训练代际漂移**——同一 run 一代内
MIGraphX 0.872x→1.02x，而官方只 0.194x→0.219x（几乎不动）。漂移敏感度是我们全图 FP16 的性质
（norm/heads 半精度放大权重尺度漂移），不是网络本身；官方靠寄存器级 FP32 norm/heads 天然吸收。
CNN（b60c320）两者几乎持平（1.2x），佐证裕量差异来自 transformer 的 norm/heads 量化而非引擎。

### contribute 内建纠错机制（代码 + 日志实证）

每次加载新网络（contribute.cpp:940-1020）依次跑：模型 sha256 → FP16-vs-FP32 quick 对照门
（19x19+矩形，cap≤6）→ 绝对参考输出门（编译内参考数据，server 端可按网络调
backendRefTestLenienceFactor）。FP16 门挂 → **自动换 FP32 evaluator 继续**（"using FP32 instead"，
本构建 ~35 nn/s）；FP32 门或参考门挂 → 拒绝运行。失败模式是降级或停，不会静默产出坏数据。
本仓库 contribute 日志实证：`Testing loaded net`(19:23:32) → `Testing loaded net okay`(19:28:56)。

### server 端检测能力（katago-server 源码确认）

上传路径 validate_game_npzdata 仅做结构校验（NaN/形状/数值范围），防灾难性损坏、不防亚限漂移；
无按用户统计 QA；rating 为对局结果贝叶斯迭代（update_bayesian_rating），对亚 0.1% 胜率值漂移
不敏感（对局随机性远大于此）；训练侧靠多客户端数据聚合稀释 + run 主人监控训练曲线。防漂移的
主防线即客户端门，设计如此。

### mixed 精度回退档验证（s11341M，quick b10）

`migraphxFP16QuantizeOps = convolution,dot`：0.747x（99% 组）/ 0.454x（max 组）通过，优于
全 FP16 在 s11001M 上的 0.872x。若未来某代网络顶爆 FP16 门，mixed（~288 nn/s，FP16 的 72%）
是远优于 FP32（~35 nn/s，9%）的中间回退档。建议：后端自动化回退链 FP16→mixed→FP32。

## 降级链实现与端到端验证（2026-09-03，commit c3819484）

### 实现

`NeuralNet::getPrecisionFallbackConfig(cfg)`（nninterface.h，全部 8 个后端实现，默认空）：
后端在 FP16 门失败时可提供一个"降精度重试配置"。contribute 在落到 FP32 前先用该配置重建
evaluator 并重跑同一套 19x19+矩形误差门。MIGraphX 后端仅在当前为全图量化时提供
`migraphxFP16QuantizeOps=convolution,dot`；其余后端行为不变。worktree（rocm-1.18.1-cap-backport
0197823a）同步了通用部分，对 ROCm 后端惰性。

### 数值口径更正 + 端到端演示

真实 contribute 门的 cap=min(7,1+maxBatch/2)=6 只限制分组大小；生产配置 batchBuckets=false 下
静态 batch-10 程序把每次 forward 补齐到 10，因此**门的数值口径是 batch-10**（此前"cap6 门
0.883x 可过"的结论口径错误——真实门会以 b10 数值判定，s11341M 的 1.02x 会实际触发降级）。

端到端演示（本地 server 下发 kata1-tf2-b10c384-s2941M-d5872M，其在 b10 门数值下超限）：
- 03:07:19 Testing loaded net（FP16 全图）
- 03:08:26 FP16 门失败 → "Trying reduced precision configuration ... before falling back to FP32"
- 03:10:12 mixed（quantizeOps=convolution,dot）通过门 → "using it for model ..." → Testing loaded net okay
- 03:10:20 对局开始，稳态 1227 nn evals/s（b10c384 小网络），数据正常上传
- forcequit 干净退出；演示网络已降级归档（保留其对局外键），server latest 恢复 s11001M

运维注意：本地 server 的 git_revision_hash_whitelist 是换行分隔文本字段，必须按行追加
（is_git_in_whitelist 按行 split），不能当 list 赋值；docker exec 需显式传
CELERY_BROKER_URL/DATABASE_URL（entrypoint 运行时导出，Config.Env 不含）。当前白名单已重建，
含 80ab6db7-dirty-migraphx；提交后新 hash（c3819484 系列）需要再入白名单。

日志：/tmp/crossnet-*.log（MIGraphX）、/tmp/crossnet-rocm-*.log（官方）；缓存：
/home/user/tmp/katago-crossnet-cache/。

### 官方 + cap 回 port 验证（已完成，2026-09-02 23:07）

1.18.1 worktree（`../KataGo-rocm-fp16exp`，FP16 实验已 revert，仅保留 cap 补丁 +
contribute 的 max-batch 日志；BUILD_DISTRIBUTED=1）：
- 快速稳定性（contribute 前置 gate）：runtests 通过；testgpuerror 19 与官方发布版逐位一致
  （0.194x，winrate 0.38757% vs 0.38758%）；runnnbatchingtest 2856 位通过；
  benchmark 423.40（avgBatchSize 9.78）。
- 真实 contribute：启动日志确认 "Neural net evaluator max batch size = 10"（官方原版为
  自动推导的 20）；稳态 ~343.8 nn/s（4 个窗口如上）；完成 17 局上传入库后 forcequit，
  日志 `All cleaned up, quitting`，共处理 736755 rows。
- 产出物：worktree 补丁未提交（setup.cpp + contribute.cpp，共 6 行改动）；运行日志
  /tmp/katago-rocmcap-run.log；base dir `katago_contribute_rocmcap_local/`；
  server 白名单新增 `92ee95c0...-dirty-rocm`。

## MIGraphX 精度范围细分：C7 安全高速回退（2026-09-04）

### 29X 与 400 的直接原因

正式 s11341M contribute 日志不是在跑之前测得 ~400 的 `all` 程序：全图 FP16 的 quick b10
门为 1.02x，客户端随即自动改用旧回退 `convolution,dot`。该日志在 rating 网络加入前有 117 个
训练窗口、总计 9,706,548 eval / 33,669.4 秒，加权 **288.29 nn/s**（窗口 rate 样本标准差
1.83）。所以 29X 与旧 mixed 的离线 286.35 完全闭合；后段 ~19X 是 rating evaluator 加入后的
混合负载，不能当同一口径。宿主机核验 PID 1264151 正是正式 ROCm `katago contribute`，状态
`T/Tl`（stopped）；DRM fdinfo 仅有 **668 KiB resident VRAM**、**712,720 KiB resident GTT**。
`rocm-smi` KFD 表显示的约 721 MB 是集显统一内存/GTT 口径，并非 721 MB 离散 VRAM。local 客户端
退出后该暂停进程仍在而 GPU use=0%，排除计算污染。

### 算子拆分与决定性负例

按真实 s11341M MIGraphX 图逐类试验。C1 先把 layout/view 算子接回 FP16 岛；再分别加入 add、mul、
softmax、sigmoid。quick 19x19（固定 669 局面）结果：

| 候选 | 相对 C1 增量 | 99% / 最差 max | 结论 |
|---|---|---:|---|
| all | 全部 | 1.02x / 0.874x | FAIL |
| 旧 mixed | 仅 convolution,dot | 0.747x / 0.454x | PASS，但 286 nn/s |
| C1 | layout/view | 0.843x / 0.465x | PASS |
| C2 | +mul,+add,+softmax | 1.12x / 0.856x | FAIL |
| C4 | +softmax | 0.843x / 0.465x | 无数值收益 |
| C5 | +add | 0.533x / 0.263x | PASS |
| **C6** | **+mul** | **1.15x / 1.38x** | **FAIL，决定性负例** |
| **C7** | **+add,+softmax** | **0.492x / 0.344x** | **PASS，最终候选** |
| C10 | +add,+sigmoid | 0.533x / 0.263x | PASS |
| C11 | +add,+softmax,+sigmoid | 0.492x / 0.344x | 与 C7 等价、无必要 |

图中 RMSNorm 反复出现 `pow -> reduce_mean -> add(epsilon) -> sqrt -> div -> mul`；全局 `mul`
还覆盖 SiLU/gating、RoPE 和 attention scaling。MIGraphX `truncate_float` 只能按算子类型选中并在
输入/输出插 convert，不能按 KataGo 节点名 pin FP32。最终 C7 因而选择：

```
convolution,dot,reshape,transpose,slice,gather,multibroadcast,concat,identity,add,softmax
```

即 layout/view + 大矩阵算子 + add/softmax 保持连通的 FP16 岛，同时把 `mul,sigmoid,pow,
reduce_mean,sqrt,div,reduce_sum,reduce_max` 留在 FP32。add 令本网络误差反而下降是融合/舍入边界的
实测非单调效应，不应推广成“更多 FP16 更正确”；安全性仍由逐网络门保证。

### 正确性：最新网 full + production 两条门均有约 2x 余量

| 配置 / 网络 | 数据集 | 局面数 | 99% / 最差 max | 判定 |
|---|---|---:|---:|---|
| all / s11341M | 19 quick | 669 | 1.02x / 0.874x | FAIL |
| all / s11341M | 19 full | 2247 | 0.969x / 0.993x | PASS，几乎无余量 |
| **C7 / s11341M** | **19 quick** | **669** | **0.492x / 0.344x** | PASS |
| **C7 / s11341M** | **19 full** | **2247** | **0.503x / 0.480x** | PASS |
| **C7 / s11341M** | **rectangle quick** | **231** | **0.526x / 0.265x** | PASS |
| C7 / s11001M | contribute 19+rectangle | 900 | verbose=false | 两次 `Testing loaded net okay` |

C7 的 s11341M full 与 rectangle 最终测试均重新计算独立 backend FP32 参照；保存/复用 FP32
输出只用于中间候选筛选，且先用 C1 正常路径复跑验证过逐项一致。真实 local-contribute 两次处理
1800 candidate rows / 约 1202 batches 后明确通过，无 `using FP32 instead`。

### 性能：保留 98% all 吞吐，追回旧回退的 36–38%

同一 s11341M、19x19、batch10、200 iterations + 30 warmup 的 3x3 Latin-square：

| 配置 | 三次 nn/s | 均值 ± 样本 SD | 相对 all |
|---|---|---:|---:|
| all | 406.57 / 395.25 / 402.40 | 401.41 ± 5.73 | 100% |
| **C7** | 395.79 / 395.21 / 395.01 | **395.34 ± 0.41** | **98.49%** |
| 旧 mixed | 286.90 / 285.00 / 287.15 | 286.35 ± 1.18 | 71.34% |

另做 C5/C7/C10 3x3 finalist Latin-square：391.82±2.53 / **396.89±1.53** / 395.78±3.70，
C7 仍最快且波动最小，但只领先 C10 0.28%，不将其解读为结构性大差距。

真实 local-contribute（s11001M、20 training games、rating=0、cap10）修正 reporter 后取得三个
严格 120.0 秒、完全位于 canary 之后的窗口：392.734 / 392.401 / 392.234，均值
**392.456 nn/s**、SD 0.255、CV 0.065%。相对历史干净 all 四窗均值 399.875 保留 **98.15%**；
相对正式旧回退加权 288.290 提升 **36.13%**（后者网络/服务器不同，仅作生产量级对照）。

### 端到端自动回退与采样工具修正

`getPrecisionFallbackConfig()` 已从 `convolution,dot` 改为 C7。用 local server 已有、
已知 all 会超限的 b10c384 演示网复验完整状态机：

1. `quantizeOps=all` 门失败；
2. 日志进入 `Trying reduced precision configuration`；
3. 实际构建完整 C7 列表；
4. 同一 19+rectangle 门处理 1800 rows / 1201 batches 后通过；
5. `Testing loaded net okay`，20 个 training game 启动；
6. forcequit 干净退出，并恢复 local server 为 s11001M enabled、演示网 disabled。

最终链路现为 **all FP16 → C7 → FP32**；C7 若随未来网络漂移超限，仍会安全落到 FP32。

同时修正 `reportPerformanceEvery`：旧实现只由 task-fetch loop 检查，队列占满后 `waitPush` 可阻塞
整盘，导致明明配置 120 秒却产生 2–20 分钟不等窗口。现在由独立 stop-monitor 每 2 秒轮询，
并用 mutex 序列化计数；实测队列饱和仍严格每 120.0 秒报告。该改动不进入搜索、batching 或推理
路径。

完整配置、原始日志、CSV 与自包含 HTML 报告位于
`benchmark-results/migraphx-precision-sweep-20260904/`。非 19x19 transformer 的原生静态 FP16
仍默认禁用；本轮结论覆盖 distributed contribute 的 19x19 buffer + rectangle-position 路径，
不外推到任意 9x9/13x13 静态 FP16 程序。

## Ryzen AI Max+ 495 / CachyOS 复测（2026-12-01）

- Radeon 8065S（`gfx1151`）使用 CachyOS 宿主机 `amdgpu` 和用户目录下的 ROCm 7.14.0。MIGraphX 2.16、固定版本 rocMLIR 和 KataGo distributed 版已原生构建。公网 `kata1` 已验证领取任务和上传。
- 495 公网 `s12502M` 在 20 局、静态 batch 10 下自动切到 C7，五个完整 120 秒窗口平均 344.25 nn eval/s。395 的 392.456 nn eval/s 来自 **实际本地 contribute**，使用 `s11001M`、C7、20 局、静态 batch 10、无 rating。模型和任务来源不同。
- 本轮冻结原公网进程，保留其 PID 和进行中的对局。离线复测使用同一个 `s11001M` 文件（SHA-256 `1881600caab9e9d85a3dd6a019e9b8e7d2c237b5f984e13ed49a8645be3077c6`），与历史归档一致。模拟命令使用 19×19、10 个固定局面、每局面 1000 visits、单 NN 线程、NHWC、单静态 batch，并保留 `attention,~dot,~fused_dot`。搜索线程数用于模拟并发压力，历史的真实多盘任务序列未重放。
- 日志位于 `benchmark-results/max495-s11001m/`。实验参数只作用于离线进程。
- 先后两次全 FP16 的 20/10 模拟为 381.82 和 356.18 nn eval/s，均低于 395 同类固定局面模拟的历史均值 398.83。495 的连续负载采样曾从 85°C、2881 MHz 变为 90°C、约 2530–2560 MHz，说明比较需要控制热状态和顺序。两台机器的散热、功耗设置和构建环境没有做配对控制。
- 395 的 398.83 模拟基线来自原生 Ubuntu 24.04 阶段。后续原生 distributed 阶段的 C7 本地 contribute 为 392.456。现有笔记和归档未找到这两组历史窗口对应的温度、时钟或功耗遥测，也未找到可单独衡量 WSL 与原生 Linux 差异的同条件配对。
- 495 的 `pp_dpm_sclk`、`pp_od_clk_voltage` 和 `amd-smi metric -c` 均报告 GPU 核心频率上限为 3000 MHz。AMD 标称 395 的 Radeon 8060S 为 2900 MHz，495 的 Radeon 8065S 为 3000 MHz，相差约 3.45%。495 本轮较早的负载快照为 2881 MHz，热机满载快照为约 2517–2526 MHz。395 的历史实测最高频点未知。[AMD 395](https://www.amd.com/en/support/downloads/drivers.html/processors/ryzen/ryzen-ai-max-series/amd-ryzen-ai-max-plus-395.html) · [AMD PRO 495](https://www.amd.com/en/products/processors/laptop/ryzen-pro/ai-max-pro-400-series/amd-ryzen-ai-max-plus-pro-495.html)

### 离线调参结果

1000 visits 粗筛中，C7 的 20/10 分别为 372.75、375.75，24/10 为 376.53，24/12 为 368.48，
28/14 为 375.32，16/8 首轮为 387.76。20/8 复测为 361.92、357.79。16/8 的首轮优势在热机下消失。
开启 HIP GEMM 调优的首轮和热缓存复跑分别为 383.99 和 361.30。

随后用已经编译的程序，按正序和逆序交错复测同一模型的 10 个局面，每局面 1500 visits。
热机采样记录到 90°C 下 GPU 利用率约 100%，时钟约 2.52 GHz。

| C7 配置（模拟并发 / 静态 batch） | 两次 nn eval/s | 均值 |
|---|---:|---:|
| 20 / 10 | 361.45、352.16 | 356.81 |
| 16 / 8 | 354.74、353.84 | 354.29 |
| 20 / 10，`MIGRAPHX_ENABLE_HIP_GEMM_TUNING=1` | 354.17、352.94 | 353.56 |

这轮复测未确认稳定收益，公网配置继续保留 20 局、batch 10。原进程 PID 261164 仍冻结。
原始数据在 `benchmark-results/max495-s11001m/`，其中 `warm-validation.log` 和
`warm-telemetry.log` 对应最后一轮。

### 495 并发和静态 batch 联合复测（2026-12-01）

继续在冻结公网进程的情况下，用 `s11001M`、C7、单 NN 线程、NHWC 和原 rocMLIR 路由模拟
19×19 搜索。粗筛使用 6 个局面、每局面 900 visits，确认轮使用 10 个局面、每局面 1500 visits。
所有轮次关闭 batch buckets。

- 固定 batch 10 时，12、16、20 并发的实际平均 batch 约为 5.94、7.87、9.8；
  测到 233.07、308.12、372.41–384.78 nn eval/s。24 和 28 并发的实际平均 batch 仍约 9.8。
- 固定 20 并发时，batch 8 / 9 / 11 / 12 的粗筛结果分别为
  375.16 / 381.24 / 359.32 / 307.41 nn eval/s。batch 11 和 12 的实际平均 batch 仍约 9.8。
- 长测中，20/9 两次为 349.39、348.75 nn eval/s。24/10 两次为 356.66、353.88，
  对应 395.16、389.08 visits/s。穿插的 20/10 为 368.27、349.75、354.34 nn eval/s，
  对应 414.58、399.53、401.18 visits/s。顺序中 GPU 报告 90°C 时，基线时钟仍从约
  2.69 GHz 下降至约 2.54 GHz。

| 热机配对配置 | 实际平均 batch | 两次 nn eval/s | 均值 nn eval/s | 均值 visits/s |
|---|---:|---:|---:|---:|
| 20 / 10 | 9.86 | 353.94、353.41 | 353.68 | 403.01 |
| 22 / 11 | 10.83–10.84 | 361.75、360.92 | 361.34 | 410.30 |

22/11 在两次交错对照中均领先，平均吞吐约 +2.2%，搜索 visits/s 约 +1.8%。
两组有效 GPU 遥测的温度中位数都是 90°C，22/11 的时钟中位数约 2.51–2.52 GHz，
20/10 约 2.54 GHz。22/11 是离线性能候选，batch 11 的精度门和实际多盘 contribute 吞吐
尚待验证。公网继续使用 20/10，原进程仍冻结。

原始日志位于 `benchmark-results/max495-s11001m/`，对应
`grid-screen.log`、`grid-finals.log`、`grid-paired.log` 及各自的 `*-telemetry.log`。

### 冻结后恢复公网自对弈的 GPU 遥测（2026-12-01）

以现有 20/10、`s12502M`、C7 公网进程做冻结／解冻阶跃，记录满载后 351 秒。GPU
冻结基线为 32°C、600 MHz。满载后最高采样到 2960 MHz、socket 功耗峰值 140 W，
第 9 秒起功耗持续回到约 120 W。核心频率在第 186 秒开始持续低于起跑中位数 5%。
最后 120 秒温度中位数 77°C，核心和内存时钟中位数 2446 和 925 MHz，GPU 利用率
仍接近 100%。核心频率相对起跑中位数 2933 MHz 下降 16.6%。

末段 SPPT、FPPT 限制计数持续增长，THM_GFX、THM_CORE、THM_SOC 计数增量为零，
整轮最高采样温度 81°C。这次采样直接观察到了功率限制，同时没有观察到 GPU 温度
限制计数增长。较早 90°C 离线压测的降频原因仍需同口径计数验证。
解冻后的前两个完整约 120 秒自对弈窗口为 390.61 和 365.62 nn eval/s。

原始 CSV、限频计数和 HTML 报告位于 `benchmark-results/gpu-thermal-20261201-175517/`。

### 装盖和拆盖的满载遥测对照（2026-12-01）

前一轮由操作者确认为拆盖，第二轮装盖并在解冻后记录 600 秒。两轮以连续五个 GPU 利用率
至少 85% 的首个读数对齐。共同的第 232–351 秒内，拆盖和装盖的温度中位数分别为
77°C、88°C，核心时钟分别为 2446、2853 MHz，socket 功耗均为 120 W。装盖的
最后 120 秒温度中位数 90°C，核心时钟 2844 MHz，满载峰值温度 91°C。

共同窗口内，拆盖的 FPPT 原始增量为 69773、THM_GFX 为零。装盖的 FPPT 增量为零，
THM_GFX 增量为 6937。装盖最后 120 秒 THM_GFX 增量为 63836。二者的限制计数形态
不同，室温、风扇转速和搜索阶段未做配对控制，单轮对照无法确定频率差的原因。

叠加 HTML、装盖 CSV 和原始计数位于 `benchmark-results/gpu-thermal-cover-on-20261201-193030/`。
