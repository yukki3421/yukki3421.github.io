---
title: "GPU 执行机制与 CUDA Graph 前置基础：从显存层级、SM/Tensor Core、算子融合到静态执行图"
date: 2026-12-08T18:00:00+08:00
draft: false
categories: ["端侧算力芯片与推理加速"]
tags: ["GPU", "CUDA Graph", "推理加速", "Roofline", "算子融合", "Nsight Systems", "端侧部署"]
description: "衔接芯片规格指标与量化编译实战之间的硬件执行课：拆解 GPU 内部显存层级、SM / Warp / Tensor Core 分工与单个 Kernel 的生命周期，用 Jetson Thor 实测数字手算 Roofline 拐点，讲清算力瓶颈、带宽瓶颈与 CPU 派单瓶颈三座大山，并系统剖析算子融合、CUDA Graph 捕获/实例化/回放机制、五大硬约束及 Nsight Systems 读图直觉。"
ShowToc: true
TocOpen: true
math: true
---

[第一篇]({{< relref "/posts/edge-inference/01-compute-basics/index.md" >}}) 把芯片手册里的 `TOPS`、`TFLOPS`、内存带宽和统一内存这些宏观指标拆清楚了。但真正往后读量化编译、算子融合和 [第五篇的 TensorRT 排错]({{< relref "/posts/edge-inference/05-thor-nvfp4-tensorrt-bug-hunt/index.md" >}}) 时，很多人还是会在几个底层问题上卡壳：

- **GPU 里面到底是怎么算的？** 为什么每次都要强调“片上 SRAM 极快、全局显存极慢”？
- **每次推理都是 CPU 发启动指令，GPU 才去内存拿数据算吗？**
- **为什么动作专家只占 4% 计算量，却吃掉将近一半耗时？**
- **CUDA Graph 捕获（Capture）到底在录什么？** 为什么在 Jetson Thor 上，开不开 CUDA Graph，延迟能差出 `25–30 ms`，而且关掉之后 GPU 功耗反而还变低了？

本文专门补上“芯片规格书”和“量化/TensorRT 实战”之间最关键的一块拼图：先在脑子里建一张 **GPU 内部硬件执行地图**，再用 Jetson Thor 实测数据把 **算力、带宽、CPU 派单** 三座大山和 **算子融合、CUDA Graph** 的物理本质一次串透。

<!--more-->

> **专栏导航｜[端侧算力芯片与推理加速]({{< relref "/posts/edge-inference/_index.md" >}})（第 2 / 5 篇）**
> 上一篇：[端侧推理算力前置基础]({{< relref "/posts/edge-inference/01-compute-basics/index.md" >}}) · 下一篇：[端侧推理加速入门：量化、ONNX 与 TensorRT]({{< relref "/posts/edge-inference/03-quantization-onnx-tensorrt/index.md" >}}) · 专题总览：[查看全专栏目录]({{< relref "/posts/edge-inference/_index.md" >}})

---

## 1. 先建一张物理地图：GPU 内部究竟由什么组成？

第一篇从宏观上对比了 CPU 和 GPU 的分工：CPU 像少数几位全能博士（核少、单核逻辑强，擅长跑操作系统、`if/else` 复杂分支和总调度），GPU 像一座塞满成千上万名流水线工人的巨型工厂（单个工人只会机械算乘加，但几千人齐刷刷一起算矩阵）。

往 GPU 芯片内部再掀开一层，只要记住 **4 样核心设施**，AI Infra 里 90% 的术语就都能对号入座：

{{< figure src="./gpu-architecture-memory-hierarchy.svg" link="./gpu-architecture-memory-hierarchy.svg" class="paper-figure-light" alt="GPU 内部存储层级与 SM 车间计算架构图：左侧为 CPU 通过 CUDA Stream 异步下发 Kernel 派工单，右侧 GPU 自顶向下包含全局显存 Global Memory（大仓库，Orin NX 实测 74.9 GB/s、Thor T4000 实测 242.0 GB/s、RTX 3090 实测 784.9 GB/s）、L2 Cache 中转仓与 GigaThread 硬件调度器，以及多个并行 SM 车间内的片上 Shared Memory SRAM、寄存器、CUDA Core 与 Tensor Core。" >}}

*图 1：GPU 内部“超级工厂”物理结构。越靠近算术核心的存储容量越小、速度越快；跨出片上缓存去碰全局显存是绝大多数推理延迟的根源。*

### 1.1 存储金字塔：为什么“搬货”往往比“算数”贵得多？

GPU 内部并不是把数据全放在一个平铺直叙的大内存里，而是严格分层的存储金字塔：

| 存储层级 | 工厂类比 | 典型容量 | 速度量级 | 存放内容与工程含义 |
| --- | --- | --- | --- | --- |
| **全局显存（Global Memory）** *(LPDDR5X / GDDR / HBM)* | 远端大仓库 | `16–128 GB` | `75–1800 GB/s` | 存放整份模型权重和层间激活张量；容量最大但最慢，**显存带宽**就是仓库大门宽度 |
| **L2 Cache（二级缓存）** | 厂区公共中转仓 | 几十 `MB` | 数 `TB/s` | **全芯片所有 SM 共用、硬件全自动缓存**；SM #0 刚从主存搬过的权重或 KV Cache 会自动留副本，其余 SM 直接命中秒拿，无需重挤显存大门 |
| **L1 / Shared Memory（SRAM）+ 寄存器** | 工位旁私有小料筐 | 每 SM 几十至百余 `KB` | **数十 `TB/s`** | **单个 SM 内部私有**；其中 L1 由硬件自动缓存，Shared Memory 则由编译器（TensorRT / Triton）手动把小块矩阵分片（Tile）搬进来反复乘加，**速度比片外主存快几十倍** |

把三块实测平台的大仓库实测搬运速度（`512 MB` Device-to-Device 拷贝带宽）拉在一起对照，就能感受到硬件代差的直观分量：

- **Jetson Orin NX 16G**：理论 `102.4 GB/s`，实测有效带宽 **`74.9 GB/s`**（达成率 `73.1%`）；
- **Jetson Thor T4000 64G**：理论 `273.0 GB/s`，实测有效带宽 **`242.0 GB/s`**（达成率 `88.7%`）；
- **RTX 3090 24G（桌面独显）**：理论 `936.0 GB/s`，实测有效带宽 **`784.9 GB/s`**（达成率 `83.9%`）。

**第一条硬件铁律**：同样算一个矩阵乘，在片上 SRAM/寄存器里算一遍几乎是瞬间完成，但每多写回、重读一次全局显存，都要排队挤过那扇只有几百 `GB/s` 的大门。

### 1.2 SM、Warp 与两种工人：CUDA Core vs Tensor Core

GPU 并不是把几千个计算核乱糟糟堆成一整块铁板，而是先把固定配置打包成一个**标准化“独立计算车间”模块**（常见架构下每 `128` 个 CUDA Core + `4` 个 Tensor Core + 专属的 L1/Shared Memory 小料筐 + 寄存器堆 + 调度器）——这 1 个标准模块就叫 **SM（Streaming Multiprocessor，流多处理器）**。

- **SM 数量像“切蛋糕”一样决定芯片档次**：同一代架构的高低配型号，核心就是复制粘贴不同数量的 SM——比如 Jetson Orin NX 有 **8 个 SM**（`1,024` 核），Jetson Thor T4000 切了 **12 个 SM**（`1,536` 核），Thor T5000 切了 **20 个 SM**（`2,560` 核），RTX 3090 塞了 **82 个 SM**（`10,496` 核）。算大矩阵时，硬件调度器把矩阵切成很多小块，所有 SM 并行领活同时开工。
- **Warp（线程束 = 32 个线程）**：SM 调度线程并不是按单个线程派活，而是把 **32 个线程捆成一队（Warp）**，同一队里 32 个人永远步调一致地执行同一条指令（SIMT 模式）。
- **车间里的两种算术工人**：
  - **CUDA Core（普通计算器）**：每次做标量加减乘除，主要承担 `Add`、`Mul`、`Gelu`、`RMSNorm`、`Softmax`、`RoPE` 等逐元素或归约杂活；
  - **Tensor Core（矩阵专用冲压机）**：大模型 `95%` 以上的计算量全靠它！它不是一个数一个数地乘，而是**在一个时钟周期内直接吃掉一整小块矩阵做乘加**（例如 `16 × 16` 矩阵分块）。

这就是为什么升级到 Blackwell 架构（Jetson Thor）后开启 **FP8** 或 **NVFP4** 提速如此剧烈：硬件直接提供了更宽的低精度 Tensor Core 冲压机——同样一个时钟周期，FP8 吞吐是 FP16 的 `2×`，NVFP4 则是 `4×`（同时大仓库搬货体积也砍成 `1/2` 和 `1/4`）。

---

## 2. 一个算子（Kernel）在 GPU 上的一生：真的是 CPU 每次发指令它才算吗？

答案很干脆：**在传统执行模式（未启用 CUDA Graph）下，是的。**

GPU 里虽然有上千个计算核，但它**不跑操作系统，也没有自主的主控制循环**。决定“先算哪一层、后算哪一层、输入和输出分别在显存哪个地址”的总指挥，始终是 **CPU（Host）**。

以神经网络里最常见的一层线性变换 \(Y = XW\) 为例，一次普通算子（CUDA Kernel）在硬件上会严格走完 4 步：

1. **CPU 切分任务并写派工单（Kernel Launch）**：CPU 把输出矩阵 \(Y\) 切成成百上千个小块（每个小块交给一个 **Thread Block**，所有 Block 合称一个 **Grid**），经过 CUDA Runtime / Driver 参数打包与校验，往 CPU-GPU 共享的环形命令队列（**CUDA Stream**）里塞进一张“派工单”（写明核函数地址、Grid/Block 尺寸、输入输出显存指针），再敲一下硬件门铃（MMIO Doorbell）通知 GPU。
2. **GPU 硬件调度器分派到各 SM**：GPU 内部的 **GigaThread 调度器** 从队列里取出这张单子，把几百个 Thread Block 均匀分给空闲的各个 SM 车间。
3. **SM 内部循环“搬货 → 加工 → 存货”**：每个 SM 从全局显存把一小块 \(X\) 和 \(W\) 分片（Tile）搬进工位旁的 Shared Memory / 寄存器 → 交给 Tensor Core 狂算矩阵乘加 → 把结果 \(Y\) 写回全局显存。
4. **收工等待下一张单子**：如果代码里紧接着还有 `BiasAdd`、`Gelu`、`Quantize`，在**没有算子融合**的情况下，下一个算子必须重新走一遍第 1–3 步——刚刚写回慢速大仓库的 \(Y\)，立刻又被重新搬回 SM！

### 一个必须厘清的细节：CPU 是异步提前塞单的

初学者常以为“CPU 发 1 个算子 → 傻等 GPU 算完 → 再发第 2 个”，其实不然。正常情况下，CPU 是**异步连续往 CUDA Stream 里塞派工单**的：

- 当算子本身够重（比如大矩阵计算需要 `200 µs`），GPU 还在吭哧算第 1 单时，CPU 早把后面几十单全塞进队列了，GPU 算完无缝接下一单——此时 CPU 每次 `5–10 µs` 的派单开销被完全**掩盖（Hidden）**在 GPU 计算时间后面；
- **真正翻车的是“小算子扎堆”**：当单个小算子在 Thor GPU 上只要 **`2–4 µs`** 就秒算完，而 CPU 走完驱动派一次单却要 **`5–10 µs`** 时，**CPU 生产派工单的速度追不上 GPU 消费的速度**！队列瞬间被吃空，GPU 每干完一单就得干等几微秒，这就是第三座大山——**CPU 派单受限（Launch-bound）**。

---

## 3. 推理为什么慢？用 Roofline 看穿三座大山

[第一篇第 4.2 节]({{< relref "/posts/edge-inference/01-compute-basics/index.md" >}}) 定性区分了算力瓶颈与带宽瓶颈。现在有了 GPU 内部地图，我们直接用 **Roofline（屋顶线）定量公式** 把 Jetson Thor T4000 跑 `pi05_libero` 的真实瓶颈算出来。

### 3.1 两行公式算出硬件拐点与算术强度

定义两个极其好用的工程指标：

1. **硬件拐点（Ridge Point）**：这块芯片每从显存搬进 `1 Byte` 数据，至少要做多少次乘加运算才能让算力单元吃饱：

$$
\text{Ridge Point} = \frac{\text{芯片对应精度稠密算力 (FLOPS)}}{\text{实测有效显存带宽 (Bytes/s)}}
$$

代入 **Jetson Thor T4000（FP8 模式）** 的真实参数（稠密算力 `300 TFLOPS`，实测有效带宽 `242 GB/s`）：

$$
\text{Ridge Point}_{\text{Thor FP8}} = \frac{300 \times 10^{12}}{242 \times 10^{9}} \approx 1240 \ \text{FLOPs/Byte}
$$

2. **算子的算术强度（Arithmetic Intensity，简称 AI）**：以一层 `FP8` 线性层 \(Y = XW\) 为例，输入有 \(M\) 个 Token，权重矩阵形状 \(K \times N\)（FP8 每个参数占 `1 Byte`）。当 \(M\) 远小于 \(K, N\) 时，访存主要花在把整块权重 \(K \times N\) 读一遍，而计算量是 \(2 M K N\)，因此：

$$
\text{AI} = \frac{\text{FLOPs}}{\text{Bytes}} \approx \frac{2 M K N}{1 \times K N} = 2M \ \text{FLOPs/Byte}
$$

把这个极简结果代入 `pi05_libero` 的两个核心阶段，立刻就能看到触目惊心的反差：

- **Gemma 2B 主干 Prefill（一次喂入 `3` 路视觉 `768` + 语言 `208` = `976` 个 Token）**：
  \(\text{AI} \approx 2 \times 976 = 1952 > 1240\) → 落在屋顶线右侧，权重搬进车间一次可以复用近千次，**Tensor Core 吃满 → 算力受限（Compute-bound）**；
- **Action Expert 动作专家 10 步去噪（每步仅喂入 `horizon = 10` 个动作 Token）**：
  \(\text{AI} \approx 2 \times 10 = 20 \ll 1240\) → 狠狠砸在带宽斜坡最底端！每一步都要把整套动作专家权重从大仓库完整搬进车间一遍，算 `20` 下就扔掉，还要串行循环 `10` 遍——**Tensor Core 利用率连 `2%` 都不到，`98%` 的时间全在干等显存搬货 → 极端带宽受限（Memory-bound）**！

{{< figure src="./three-bottlenecks-roofline-timeline.svg" link="./three-bottlenecks-roofline-timeline.svg" class="paper-figure-light" alt="端侧大模型推理三大瓶颈对比图：上半部分展示 Jetson Thor T4000 FP8 拐点 1240 FLOPs/Byte 下的 Roofline 曲线，对比 Gemma 2B Prefill（M=976，AI=1952，算力受限）与 Action Expert 去噪（M=10，AI=20，极端带宽受限）；下半部分展示 Nsight Systems 时间轴上算力受限（密实宽块）、带宽受限（等距细条）与 CPU 派单受限（满屏粉白空白气泡）三种视觉特征。" >}}

*图 2：上栏用 Thor T4000 FP8 实测参数定量解释“4% 算量的动作专家为何占掉 49.5% 耗时”；下栏展示三种瓶颈在 GPU 时间轴上的典型形态。*

### 3.2 三座大山与推理加速的“三板斧”

把三类瓶颈和对应的优化手段摆在一张表里，整个端侧推理加速体系就再也不会混淆：

| 瓶颈类型 | 物理根因 | 典型场景（以 `pi05_libero` 为例） | 核心解药 |
| --- | --- | --- | --- |
| **1. 算力受限** *(Compute-bound)* | 算术强度高于硬件拐点，Tensor Core 满载 | SigLIP 视觉编码、Gemma 2B 长序列 Prefill（`976` Token） | **低比特量化（FP8 / NVFP4）**：唤醒更宽的低精度 Tensor Core 冲压机，单拍吞吐翻 `2×–4×` |
| **2. 带宽受限** *(Memory-bound)* | 算术强度远低于拐点，搬运权重与中间特征时间远大于计算时间 | Action Expert 10 步去噪（`10` Token）、LLM Decode、大量逐元素小算子 | **① 低比特量化**（权重体积减半/减至 1/4）；**② 算子融合（Kernel Fusion）**（把相邻算子焊成 1 个核，中间结果留在片上 SRAM/寄存器，省掉来回写主存！） |
| **3. 派单受限** *(Launch-bound)* | 小算子数量高达数千个，GPU 几微秒算完，CPU 逐个派单跟不上，时间轴出现大量气泡 | VLA 全图 `3,600–5,300` 个细碎 Kernel（尤其 ARM 端侧 CPU） | **CUDA Graph**：Warmup 录成静态执行图，推理时 CPU 只发 **1 条指令**全部下发 |

> **顺手串联后面的文章**：
> - [第三篇]({{< relref "/posts/edge-inference/03-quantization-onnx-tensorrt/index.md" >}}) 会把 **低比特量化（Q/DQ、W8A8、FP8、NVFP4）** 和 **算子融合（比如 `MatMul + Bias + ReLU` 留在寄存器重缩放）** 拆到逐位公式；
> - [第五篇]({{< relref "/posts/edge-inference/05-thor-nvfp4-tensorrt-bug-hunt/index.md" >}}) 追查的 TensorRT `10.16` 编译器 Bug，正是 Myelin 后端为了省显存带宽、把 `up_proj(FP4) + Mul + down_proj 动态量化` 焊成一个尾融合核 `__myl_FcMulDyna` 时漏算了常量哈希！

---

## 4. CUDA Graph 详解：从“逐道点菜”到“整桌宴席一键开炒”

前面两类优化（量化 + 算子融合）把每个算子越压越快，反而把第三座大山——**CPU 派单开销**——推到了台前。

### 4.1 为什么在 Thor 上，开不开 CUDA Graph 能差出 `25–30 ms`？

一次 `pi05_libero` 完整推理（含视觉、18 层主干和 10 步动作专家循环），即便经过 TensorRT 算子融合，整张引擎里依然剩下 **`3,600–5,300` 个独立 GPU Kernel**。

- 如果靠 CPU 逐个派单，按平均每次微秒级调度间隙累计，光“发指令 + GPU 空等”就能白白吞掉 **二三十毫秒**；
- 我们在 Jetson Thor T4000 上有一组极其直观的实测对照（见 [第五篇]({{< relref "/posts/edge-inference/05-thor-nvfp4-tensorrt-bug-hunt/index.md" >}})）：
  - **开启 CUDA Graph**：纯 FP8 端到端 **`75.8 ms`**（模型 `70.7 ms`，稳态 GPU 功耗 **`37.4 W`**），修复版 `gateup_proj` FP8+NVFP4 端到端 **`63.5 ms`**；
  - **被迫关闭 CUDA Graph**（`--markDebug` 调试版禁用图捕获）：同款 4-bit 引擎端到端延迟暴涨到 **`90.9 ms`**（模型 `85.0 ms`，凭空慢出近 `30 ms`！），而且 `tegrastats` 实测 **GPU 功耗反而从 `37.4 W` 暴跌到 `22.7 W`**！

这个反直觉的功耗现象，正好是 **Launch-bound（派单受限）** 最硬核的物理证据：**GPU 功耗低不是变省电了，而是它一半时间在干等 CPU 发下一条指令，根本没干活！**

### 4.2 CUDA Graph 的三阶段生命周期

把 CUDA Graph 理解成“从点一道菜炒一道，升级成提前录好整桌宴席菜单一键开炒”，它在 CUDA 驱动底层严格分为 **3 个阶段**：

{{< figure src="./cuda-graph-lifecycle-vs-eager.svg" link="./cuda-graph-lifecycle-vs-eager.svg" class="paper-figure-light" alt="传统逐个 Kernel 派单与 CUDA Graph 三阶段生命周期对比图：上半部分展示无 CUDA Graph 时 CPU 逐个下发数千次派工单导致 GPU 时间轴布满空白等待气泡（Thor 实测延迟 90.9 ms、GPU 功耗 22.7 W）；下半部分展示 CUDA Graph 经 Capture 录制固定显存槽位、Instantiate 打包连续硬件命令包，并在推理期仅执行数据拷贝加 1 次 graph.replay() 即可让 GPU 无缝满载连跑（省回 25–30 ms）。" >}}

*图 3：传统逐个派单 vs CUDA Graph 三阶段机制。Warmup 阶段多花几十毫秒构图，换来之后每一次推理都只有 1 次 CPU 发射开销。*

1. **捕获（Stream Capture，只在 Warmup 做 1 次）**：
   - 调用 `cudaStreamBeginCapture(stream)`（PyTorch 封装为 `with torch.cuda.graph(g):`），让一条独立 CUDA Stream 切进“录像模式”；
   - 代码按正常顺序把整张 TensorRT 引擎跑一遍——注意，此时驱动**并不真正去算**，而是把所有 Kernel 节点、执行依赖、以及每个张量的**显存指针地址**全部拦截记录下来，形成一张静态有向无环图蓝图（`cudaGraph_t`）。
2. **实例化（Instantiate，只在 Warmup 做 1 次）**：
   - 驱动调用 `cudaGraphInstantiate` 对蓝图做验证、资源预绑定和指令打包，编译成 GPU 硬件可直接吞下的可执行图（`cudaGraphExec_t`）。
   - 这一步需要几毫秒到几十毫秒，但只做一次。
3. **回放（Replay，之后每一次正式推理）**：
   - 每次来新观测画面，CPU 只需要把新数据拷贝到预先绑定的**固定输入显存槽位**，然后发出 **1 条指令 `graph.replay()`**（底层即 `cudaGraphLaunch`）；
   - GPU 硬件命令处理器拿到整本命令包后，按顺序连续跑完几千个核，中间不再等 CPU 吭声！

### 4.3 看一段真实的 TensorRT 接入逻辑

在 OpenPi 的 TensorRT 封装脚本（`trt_torch.py`）里，接入 CUDA Graph 的核心骨架只有短短二十几行，注意看**静态显存槽位**和**先普通 Warmup 再捕获**两个细节：

```python
class TrtEngineWrapper:
    def __init__(self, engine):
        self.engine = engine
        self.context = engine.create_execution_context()
        self._cuda_graphs = {}  # 按输入 Shape 签名缓存多张图

    def _capture_cuda_graph(self, named_inputs, stream):
        # 1. 分配持久化静态显存槽位（地址在整张图的生命周期内永不改变）
        in_bufs = {k: v.contiguous().clone() for k, v in named_inputs.items()}
        out_bufs = self._alloc_outputs()
        for name, buf in {**in_bufs, **out_bufs}.items():
            self.context.set_tensor_address(name, buf.data_ptr())

        # 2. 先在非捕获状态下普通预热 1 次，避免把 TensorRT 一次性初始化动作误录进图里
        self.context.execute_async_v3(stream.cuda_stream)
        stream.synchronize()

        # 3. 进入录像模式，捕获整张 TensorRT 引擎执行流
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            self.context.execute_async_v3(stream.cuda_stream)

        return {"graph": graph, "in_bufs": in_bufs, "out_bufs": out_bufs}

    def infer(self, named_inputs):
        sig = tuple((k, tuple(v.shape), v.dtype) for k, v in named_inputs.items())
        entry = self._cuda_graphs.get(sig)
        if entry is None:
            entry = self._capture_cuda_graph(named_inputs, self.stream)
            self._cuda_graphs[sig] = entry

        # 4. 正式推理：把新数据拷进固定输入槽位 -> 一条指令回放整张图！
        for k, v in named_inputs.items():
            entry["in_bufs"][k].copy_(v)
        entry["graph"].replay()
        return {k: v.clone() for k, v in entry["out_bufs"].items()}
```

这段代码里藏着几乎所有工程最佳实践，接下来逐条拆开看为什么必须这么写。

### 4.4 工程落地的 5 条硬约束与高频踩坑

CUDA Graph 用“静态锁死”换来了极致低延迟，但也带来了 5 条必须遵守的硬约束：

1. **显存指针地址必须固定（警惕输出原地覆写）**
   - 捕获时把 `in_bufs` 和 `out_bufs` 的显存地址直接写死在了图里。推理时绝不能把新创建的张量直接替换指针，必须用 `.copy_()` 把新数据搬进原槽位；
   - 同理，下一次 `replay()` 会**直接原地覆盖** `out_bufs` 里的内容——如果上层控制循环还要保留历史动作帧，返回值一定要 `.clone()` 出来。
2. **输入 Shape 必须静态（变长场景要用多档位缓存）**
   - 不同 Shape 对应的 Grid/Block 切分和中间缓冲区尺寸都不一样，一张图只能服务一种固定形状；
   - 像咱们 `build_engine.sh` 锁死 `MAX_BATCH=1, ACTION_HORIZON=10` 只需要 `1` 张图（日志里显示 `1 shape signature(s)`）；若是服务端变长 Batch（如 vLLM / TensorRT-LLM），通常按 `bs = 1, 2, 4, 8, 16...` 预先捕获多张图做 **Bucket 缓存**，来请求时向上补零对齐（Padding）。
3. **捕获期间严禁任何 CPU-GPU 同步与动态分支**
   - 只要图内代码里混进了 `if x.sum() > 0:`、`tensor.item()`、`print(tensor)`、`cudaDeviceSynchronize()` 或同步版 `cudaMemcpy`，意味着中途必须停下来把数据拷回 CPU 看结果再决定走哪条分支——CUDA Graph 捕获会立刻报错中断。
   - 这也是为什么 VLA 里的 10 步去噪循环在导出 ONNX 时会被静态展开成固定 10 步。
4. **必须在非默认流（Non-default Stream）上捕获**
   - CUDA 传统默认流（Stream `0`）带有隐式全局同步语义，CUDA 明确禁止在默认流上做 Stream Capture。使用 `torch.cuda.graph()` 时务必确保运行在独立的 `torch.cuda.Stream()` 上（PyTorch 的上下文管理器默认也会自动帮你切到侧流）。
5. **所有算子与引擎都必须支持流捕获（`stream capturable`）**
   - 只要引擎内部藏着会触发运行时调试回调、非池化 `cudaMalloc` 或同步检查的节点，TensorRT 就会直接把整张引擎标为 **不可流捕获**；
   - **真实踩坑案例（见 [第五篇]({{< relref "/posts/edge-inference/05-thor-nvfp4-tensorrt-bug-hunt/index.md" >}})）**：用 `trtexec --markDebug` 标记 17 个中间张量来打断有 Bug 的融合核时，精度虽然立刻恢复到 `0.99942`，但运行时一进 CUDA Graph 捕获就直接报错：
     `IExecutionContext::enqueueV3: Error Code 4 (The CUDA stream is in capturing mode, but this TRT engine is not stream capturable)`
     只能被迫回退逐个派单，平白多出近 `30 ms` 延迟。最终必须改用纯静态结构改动（`gateup_proj + Slice`）绕过 Bug，才能同时保住高精度和 CUDA Graph！

> **补充一个显存权衡**：每缓存一张 CUDA Graph，都会额外占用一份静态缓冲区和驱动命令结构显存。如果在显存极度吃紧的服务器上部署多档位 LLM 服务（如 vLLM），常会看到 `--enforce-eager` 开关——它的核心作用之一就是关闭 CUDA Graph，用延迟换显存空间。

---

## 5. 把三板斧串成闭环：打开 Nsight Systems 时你该盯什么？

学完 GPU 内部结构、Roofline 三座大山和 CUDA Graph 后，再打开 **NVIDIA Nsight Systems（`nsys`）** 看性能时间轴，就不再是一团看不懂的彩色条纹了。你可以直接按这张对照表“看图诊断”：

| 你在 Nsight Systems 时间轴上看到的现象 | 背后的硬件真相 | 优先排查与优化方向 |
| --- | --- | --- |
| `CUDA HW` 行里是**宽大密实、几乎无间隙的色块**（单核 `> 100 µs`） | **算力受限**（Tensor Core 吃满，典型如视觉 / Prefill 大 GEMM） | 上更低精度（`BF16 → FP8 → NVFP4`）唤醒更宽 Tensor Core |
| `CUDA HW` 行里出现**周期性重复的一长串等距细条**（例如连续重复 10 遍），且耗时占比远超算量占比 | **带宽受限**（反复搬运权重却只算少量 Token，典型如 10 步动作去噪） | 权重降位宽（FP8 / FP4）、检查算子融合是否生效、从算法层减少去噪步数 |
| `CUDA HW` 细小色块之间有**大量空白缝隙**，同时上方 `CUDA API` 行挤满密密麻麻的 `cudaLaunchKernel` | **CPU 派单受限**（GPU 算得太快，队列空等 CPU 发指令） | 开启 **CUDA Graph**；若已开却无效，检查是否触发了 `not stream capturable` 回退 |
| 两段连续 GPU 计算之间出现长达数毫秒的大空白，上方 Python 线程 CPU 占用 `100%` | **Host 前后处理 / 同步卡顿**（如未缓存 Tokenizer、CPU 图像缩放、多余的 `.cpu()` 同步） | 用 `nvtx.annotate` 打阶段书签定位具体 Python 函数，缓存分词或将预处理下沉 GPU |

一句话总结端侧推理加速的完整闭环：**量化（降位宽）**同时削弱算力与带宽两座大山，**算子融合**把中间结果留在片上 SRAM 消灭多余主存读写，**CUDA Graph** 把剩下的几千次派单合并成一次发射消灭气泡——理解了 GPU 这座工厂的运转规律，后面无论看量化公式、读 Netron 计算图还是追查 TensorRT 底层 Bug，全都能一眼看到物理本质。

---

## 专栏系列导航

- **所属专栏**：[端侧算力芯片与推理加速（专题目录）]({{< relref "/posts/edge-inference/_index.md" >}})
- **上一篇**：[第一篇｜端侧推理算力前置基础：FLOPs、TOPS、内存带宽与统一内存]({{< relref "/posts/edge-inference/01-compute-basics/index.md" >}})
- **下一篇**：[第三篇｜端侧推理加速入门：从 PyTorch BF16 到量化、ONNX 与 TensorRT]({{< relref "/posts/edge-inference/03-quantization-onnx-tensorrt/index.md" >}})
- **第四篇**：[第四篇｜VLA 端侧量化实战与 OpenPi 编译踩坑：从 Jetson 环境、校准漂移到脚本精读]({{< relref "/posts/edge-inference/04-openpi-thor-quantization-practice/index.md" >}})
- **第五篇**：[第五篇｜Jetson Thor 升级 TensorRT 10.16 后 NVFP4 精度暴跌：一次 64GB OOM 与 Myelin 编译器哈希冲突的完整排查]({{< relref "/posts/edge-inference/05-thor-nvfp4-tensorrt-bug-hunt/index.md" >}})
