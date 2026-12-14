---
title: "Jetson Thor 升级 TensorRT 10.16 后 NVFP4 精度暴跌：一次 64GB OOM 与 Myelin 编译器哈希冲突的完整排查"
date: 2026-12-14T17:30:00+08:00
draft: false
categories: ["端侧算力芯片与推理加速"]
tags: ["VLA", "OpenPi", "Jetson", "TensorRT", "NVFP4", "Myelin", "量化", "端侧部署"]
description: "在 64GB Jetson Thor T4000 升级到 JetPack 7.2.2（TensorRT 10.16.1.11）后，按官方流程部署 OpenPi π₀.₅（FP8 + NVFP4）先后遇到 64GB 导出 OOM 和精度暴跌（动作余弦相似度在合成图跌至 -0.5866、真实 LIBERO 仅 0.6764）。本文先修掉 OOM 并补齐 FP4/NVFP4 与 Myelin 底层概念，再通过六步控制变量定位出 Myelin __myl_FcMulDyna 缓存哈希冲突 Bug，最后用 gateup_proj 融合在保留 CUDA Graph 的前提下将精度恢复至 0.99938（63.54 ms / 15.74 FPS）。"
ShowToc: true
TocOpen: true
math: true
aliases:
  - /posts/edge-inference/04-thor-nvfp4-tensorrt-bug-hunt/
---

[上一篇]({{< relref "/posts/edge-inference/04-openpi-thor-quantization-practice/index.md" >}}) 把 Jetson 端侧部署 OpenPi（\(\pi_{0.5}\)）的环境分层、校准漂移和脚本踩坑梳理了一遍。按理说，照着 Jetson AI Lab 官方流程走完，把 `pi05_libero` 编成 `FP8 + NVFP4` 引擎就能直接上机了。

但换到一块刚刷好 **JetPack `7.2.2`（L4T `R39.2.2`）**、容器升级到 **`nvcr.io/nvidia/pytorch:26.05-py3`（TensorRT `10.16.1.11`）** 的 **Jetson Thor T4000（64GB）** 上复现时，接连撞上两个反常问题：

1. **导出先直接 OOM**：按默认脚本跑 32 帧校准和 ONNX 2DQ 转换，在 64GB 统一内存的板子上直接被 Linux OOM Killer 强杀。
2. **编出引擎后速度更快了，精度却彻底崩了**：`FP8 + NVFP4` 单次推理只要 `57.2 ms`（比旧版 JetPack `7.1` 上的 `63.1 ms` 还快），但拿原版 PyTorch BF16 对账，合成图余弦相似度跌到了 **`-0.5866`**，换真实 LIBERO 抽检 5 帧均值也只有 **`0.6764`**——机械臂根本没法跑。

本文按真实的排错逻辑展开：先还原新旧环境差异并修掉 64GB 导出 OOM，再带着问题补齐看懂排查所需的 4 个底层概念（含从科学计数法拆解 FP4 `E2M1` 与 NVFP4 两级缩放），接着用六步控制变量把根因锁定在 **TensorRT `10.16.1.11` Myelin 编译器的缓存哈希冲突 Bug**（已提交 [NVIDIA/TensorRT#5012](https://github.com/NVIDIA/TensorRT/issues/5012)），最后对比两种绕过方案，给出保留 CUDA Graph、实测 `63.54 ms / 15.74 FPS / 余弦 0.99938` 的落地补丁（已提 PR [jetson-ai-lab/jetson-ai-lab#1](https://github.com/jetson-ai-lab/jetson-ai-lab/pull/1)）以及可直接运行的复现脚本。

<!--more-->

> **专栏导航｜[端侧算力芯片与推理加速]({{< relref "/posts/edge-inference/_index.md" >}})（第 5 / 5 篇）**
> 上一篇：[VLA 端侧量化实战与 OpenPi 编译踩坑]({{< relref "/posts/edge-inference/04-openpi-thor-quantization-practice/index.md" >}}) · 专题总览：[查看全专栏目录与阅读路线]({{< relref "/posts/edge-inference/_index.md" >}})

---

## 1. 现场还原：环境差异与两个拦路虎

在展开底层原理之前，先把问题现场交代清楚：到底升级了哪些组件，出现了什么矛盾数据，以及为什么 64GB 板子在第一步导出就会爆内存。

### 1.1 新旧环境对比与异常现象

同样一份 `pi05_libero` 权重、同一套官方脚本，官方在 T5000（128GB）上公布的 `FP8 + NVFP4` 参考指标是 `48.84 ms` / 余弦 `0.9946`，此前同款 T4000（64GB）在旧版 JetPack `7.1` 上也能跑到 `0.987`。把新旧两套环境拉到一张表里对比，矛盾点立刻就浮出来了：

| 对比项 | 旧版 JetPack `7.1` 基线（同款 T4000 64GB） | 本次新环境（同款 T4000 64GB） |
| :--- | :--- | :--- |
| 系统 / JetPack | JetPack `7.1`（L4T `R38.4`） | JetPack `7.2.2`（L4T `R39.2.2`，驱动 `595.113`） |
| 容器镜像 | JP `7.1` 配套镜像 | `nvcr.io/nvidia/pytorch:26.05-py3` |
| CUDA / TensorRT | CUDA `13.0` / 早期 TRT `10.x` | CUDA `13.2` / **TensorRT `10.16.1.11`** |
| ModelOpt / ONNX | 旧版（`fp4qdq_to_2dq`） | ModelOpt `0.43.0`（`NVFP4QuantExporter`）/ ONNX `1.18.0` |
| 实测板端显存带宽 | — | D2D `242.0 GB/s`（理论 `273 GB/s`，达成率 `88.7%`） |
| PyTorch BF16 | `187.8 ms` | `153.3 ms`（真图 `158.3 ms` / 模型 `150.1 ms`） |
| TensorRT 纯 FP8 | `76.4 ms` / 余弦 `0.99` | `75.81 ms`（模型 `70.74 ms`）/ 10 帧余弦 **`0.99958`** |
| TensorRT `FP8 + NVFP4`（未修） | `63.1 ms` / 余弦 `0.987` | `57.2 ms`（真图 `57.93 ms`）/ **合成图 `-0.5866`、真图 `0.6764`** |

可以看到，新镜像的 PyTorch BF16 和 TensorRT 纯 FP8 不仅全部正常，纯 FP8 甚至跑出了 `0.99958` 的高精度；偏偏只要打开 `--enable_llm_nvfp4`，延迟降到了 `57 ms`，精度却直接垮掉。

### 1.2 先扫清第一个拦路虎：64GB Thor 导出阶段必 OOM

在测出上面那组精度数据之前，64GB 的 T4000 其实先卡死在了 ONNX 导出阶段。官方脚本主要在 128GB 的 T5000 上验证，内存余量很大；换到 64GB 统一内存的板子上，脚本里有三处内存峰值叠在一起，直接触发 Linux OOM Killer：

1. **校准阶段偷偷加载了第二份 7 GB 模型**：`pytorch_to_onnx.py` 主流程已经载入了一份完整的 `pi05_libero`（约 `7 GB`），但调用 `calibration_data.py` 构造校准集时，后者只为了拿一下预处理函数 `policy._input_transform`，又调了一次 `create_trained_policy()`，平白多吃一份 7 GB 权重，还一直挂在 `self.policy` 上不释放。
2. **PyTorch 还没卸货，就在同进程做 2DQ 重写**：`torch.onnx.export` 刚吐出带 `Q/DQ` 节点的 ONNX 文件时，PyTorch 权重、CUDA 分配器缓存和 ModelOpt 量化状态全还占着内存；脚本紧接着就在同一进程里用 `onnx.load` 把十几 GB 外部权重读进 CPU 内存做 AdaRMS 折叠和 2DQ 转换。因为 Jetson 是 CPU/GPU 共享同一块 64GB 物理内存（[第一篇]({{< relref "/posts/edge-inference/01-compute-basics/index.md" >}}) 讲过的统一内存架构），两边同时占满就直接崩了。
3. **编译阶段默认 `MAX_BATCH=4`**：`build_engine.sh` 默认按最大 Batch=4 申请编译期 Workspace，而端侧真机推理只需 `Batch = 1`。

这三处问题改起来都很直接（已一并包含在 [jetson-ai-lab#1](https://github.com/jetson-ai-lab/jetson-ai-lab/pull/1) 中）：

- **`calibration_data.py`**：给 `CalibrationDataset` / `load_calibration_data` 加上可选参数 `input_transform=None`，主流程直接把现成的 `policy._input_transform` 传进去复用；即使脚本单独运行，也在取完变换函数后立刻 `del policy; gc.collect(); torch.cuda.empty_cache()`。
- **`pytorch_to_onnx.py`**：先以 `run_postprocess=False` 完成 `torch.onnx.export` 落盘，随后立刻删掉 `policy` 和 `model` 并清理 CUDA 显存缓存，腾出几十 GB 内存后再执行 `postprocess_onnx_model()`（AdaRMS 折叠 + 2DQ 转换）。
- **`build_engine.sh`**：显式传入 `MAX_BATCH=1 ACTION_HORIZON=10`，宿主机同时配 `32 GB` NVMe Swap 兜底。

改完后，64GB Thor 一条命令 `9 分 23 秒` 跑通校准、导出与 2DQ 全流程，全程零 OOM。拿到可运行的引擎后，接下来要面对的就是真正棘手的问题：**为什么纯 FP8 是 `0.99958`，开了 NVFP4 却掉成 `0.6764`？**

---

## 2. 底层前置补课：看懂 NVFP4 排错只需 4 个概念

如果你已经读过 [第二篇]({{< relref "/posts/edge-inference/02-gpu-execution-and-cuda-graph/index.md" >}}) 和 [第三篇]({{< relref "/posts/edge-inference/03-quantization-onnx-tensorrt/index.md" >}})，对量化和 TensorRT 离线编译应该有基本印象。这次故障卡在比较底层的格式细节和编译器机制上，下面按 **“模型分工 → 数据格式 → 排查工具 → 编译器底座”** 的顺序补齐 4 个概念，后面的排查和根因分析才能一气呵成。

### 2.1 模型分工：`FP8 + NVFP4` 到底量化了哪一块？

`pi05_libero` 一共有 `3.62B` 参数，单次推理（输入 3 路 `224×224` 图像 + 文本指令，输出 `horizon=10` 步机械臂动作）计算量约 `2.82 TFLOPs`，由三个子模块串在一起：

| 子模块 | 参数规模 | 算量占比 | `--enable_llm_nvfp4` 实际精度 | 这样分配精度的原因 |
| :--- | :---: | :---: | :---: | :--- |
| **SigLIP 视觉编码器** | `415M` | `15.5%` | `FP8` | 在 Thor 上只占约 `10 ms`，压到 4-bit 省不了多少时间，还容易损失细粒度图像特征 |
| **Gemma 2B 语言主干（18 层）** | 约 `2.0B` | `80.5%` | **`NVFP4`（4-bit）** | 占全网八成以上计算量和最大体积，压成 4-bit 提速和瘦身收益最大，且语言主干对低比特容忍度相对更高 |
| **Action Expert 动作专家** | `694M` | `4.0%` | `FP8`（敏感层留 `FP16`） | 每次推理要循环做 10 步去噪，每步误差都会往后滚雪球，且直接输出机械臂 7 自由度控制量，留在 FP8 更稳妥 |

所以，打开 `--enable_llm_nvfp4` 并不是把整张网络全部压成 4-bit，而是 **只把最重、最耗算力的 Gemma 2B 语言主干压成 NVFP4**，视觉和动作头继续留在 FP8（官方、旧版 JetPack `7.1` 基线以及本次测试使用的都是同一套配置）。

### 2.2 数据格式：FP4（`E2M1`）怎么编码，NVFP4 为什么要两级缩放？

#### 第一步：从科学计数法看懂 FP4（`E2M1`）——什么是倍率、正规数与次正规数？

4 个比特一共只能拼出 \(2^4 = 16\) 种二进制组合。FP4（`E2M1`）之所以只能存 `0, ±0.5, ±1, ±1.5, ±2, ±3, ±4, ±6`（最大是 `6`，最小非零是 `0.5`），用中学的**科学计数法**对照一眼就能算明白。

十进制里我们写 `3000`，会写成 `3.0 × 10³ = 3.0 × 1000`——前半截 `3.0` 是有效数字，后半截 `1000` 是放大倍数。计算机只认二进制，把底数 `10` 换成 `2`，所有浮点数都写成同一个样子：

`浮点数 = ± 有效数字 × 2^(档位)`

FP4 把 4 个 bit 拆成三段：**1 位符号 `S` + 2 位指数 `E` + 1 位尾数 `M`**，而且因为 4 bit 太金贵，**不留 `Inf`（无穷大）和 `NaN`（非数字）**，16 种组合全部拿来存有限实数：

1. **什么是“倍率”？**  
   中间 2 位指数 `E`（二进制 `00 / 01 / 10 / 11`，对应十进制 `0 / 1 / 2 / 3`）用来选后面 `2` 的几次方。因为二进制的 `E` 本身没有负号，标准规定算档位时统一减去一个偏移量 \(\mathrm{Bias} = 2^{2-1} - 1 = 1\)，由此得到三档放大倍数（即“倍率”）：
   - `E = 01`（1）→ 档位 `1 - 1 = 0` → 倍率 `2⁰ = ×1`（原样不动）
   - `E = 10`（2）→ 档位 `2 - 1 = 1` → 倍率 `2¹ = ×2`（放大 2 倍）
   - `E = 11`（3）→ 档位 `3 - 1 = 2` → 倍率 `2² = ×4`（放大 4 倍；普通浮点数会把全 1 留给 `Inf/NaN`，FP4 不留，所以能用到 `×4`）
2. **什么是“正规数（Normal）”？为什么小数点前默认带 `1.`？**  
   十进制科学计数法要求小数点前必须是非零数字（`1~9`），例如写 `3.0 × 10²` 而不是 `0.3 × 10³`。换成二进制就更省事：**非零数字只有唯一一个，就是 `1`。** 既然规范写法的小数点前永远是 `1.`，硬件干脆省掉不存它，解码时自动在尾数 `M` 前面补上 `1.`。  
   这里尾数 `M` 只有 1 个 bit，落在二进制小数第一位上（权值为 `1/2 = 0.5`）：`M = 0` 自动补成 `1.0`，`M = 1` 自动补成 `1.5`。这种默认前面补 `1.` 的数就叫 **正规数**，把 `1.0 / 1.5` 分别乘上面三档倍率，就得到 6 个正数：
   - `×1` 档：`1.0`、`1.5`
   - `×2` 档：`2.0`、`3.0`
   - `×4` 档：`4.0`、`6.0` ← **最大值 `6` 就是 `1.5 × 4` 算出来的。**
3. **什么是“次正规数（Subnormal）”？为什么 `E = 00` 的倍率跟 `E = 01` 一样保持 `×1`？**  
   上面这套规则有个明显漏洞：**如果每个数前面都硬补 `1.`，那数字 `0` 根本写不出来。** 于是 IEEE 浮点数专门给 `E = 00` 开了一个特例：把隐含前缀从 `1.` **改成 `0.`**，同时把倍率锁死在和最低一档正规数（`E = 01`）一样的 **`×1`**（即 \(2^{1-\mathrm{Bias}}\)），而不是继续降成 \(2^{0-\mathrm{Bias}} = 0.5\)：
   - `0 00 0` → `0.0 × 1 = 0`（`1 00 0` 对应 `-0`，所以 16 个编码实际对应 **15 个不重复的实数刻度**）
   - `0 00 1` → `0.5 × 1 = 0.5` ← **最小非零刻度 `0.5` 就是这么来的。**
   - **为什么倍率不能降成 `×0.5`？** 算一下对比就明白了：如果强行按 `×0.5` 算，`0 00 1` 会变成 `0.25`，数轴就成了 `0 → 0.25 → 1.0 → 1.5`，`0.25` 到 `1.0` 之间凭空裂出一道 `0.75` 的大断层；把倍率锁死在 `×1` 后，数轴变成 **`0 → 0.5 → 1.0 → 1.5 → 2.0`**，按 `0.5` 等距无缝衔接（这就是 IEEE 754 里的**渐进下溢**设计，对 FP32 / FP16 / FP8 / FP4 全都适用）。

把符号位 `S` 改成 `1` 取对称负号，FP4（`E2M1`）的全部编码与数轴分布如下图 1 所示：

{{< figure src="./fp4-e2m1-bit-layout.svg" link="./fp4-e2m1-bit-layout.svg" class="paper-figure-light" alt="FP4 E2M1 位结构、16 种编码推导与非均匀数轴刻度图：1 位符号 S、2 位指数 E（Bias=1）、1 位尾数 M，不设 Inf 与 NaN，正半轴 8 种编码对应 0、0.5、1.0、1.5、2.0、3.0、4.0、6.0，数轴呈现零附近步长 0.5、中段 1.0、两端 2.0 的非均匀分布。" >}}

*图 1：FP4（`E2M1`）4 位编码全展开与 `[-6, +6]` 非均匀数轴分布。*

#### 第二步：为什么还需要 NVFP4 的两级缩放与 2DQ？

看懂图 1 就立刻会发现一个现实难题：FP4 刻度上限只有 `6`、最小非零只有 `0.5`（绝对值 `< 0.25` 会归零，`> 6` 会削顶）。如果一整层只共用一把尺子，会立刻发生“大数挤死小数”。拿 32 个数手算一下：
- **前 16 个数**都很小，最大才 `0.1`（比如 `[0.08, -0.05, 0.03, ...]`）；
- **后 16 个数**里混进了一个大数 `60.0`（比如 `[1.2, -3.0, ..., 60.0]`）。

如果这 32 个数共用同一把尺子，为了把 `60.0` 塞进最大刻度 `6`，全体都得先除以 `10`：`60.0 / 10 = 6.0` 存得很准，但前面那些小数变成 `0.08 / 10 = 0.008`，远小于 `0.25`，四舍五入全被碾成了 `0`，信息直接丢光。

NVIDIA 的 **NVFP4** 用 **两级缩放**（Two-level Scaling）来解决这个问题：

1. **第一级：微块级尺子（`block_size = 16`，`FP8 E4M3`）**——每连续 16 个数切成一个小组，各配各的局部缩放因子：
   - 前 16 个小数（最大 `0.1`）配一把小尺子 `0.1 / 6 ≈ 0.0167`：`0.08 / 0.0167 = 4.8` 存成刻度 `4`，`-0.05 / 0.0167 = -3.0` 精准存成 `-3`。原本挤在 `[-0.1, 0.1]` 里的小数字被等比例放大、刚好铺满 `[-6, 6]` 这 16 个刻度，不再被压成 `0`；
   - 后 16 个大数（最大 `60.0`）配自己的大尺子 `60.0 / 6 = 10.0`，各算各的，互不干扰。
   - **为什么微块尺子要存成 `FP8 (E4M3)`？** 因为每 16 个数就要多存 1 把尺子。如果尺子用 `FP32`（32 bit），平摊到每个数上是 `32 ÷ 16 = 2 bit`，4-bit 模型会立刻膨胀成 `6 bit`；改成 `FP8 (E4M3)`（8 bit），平摊下来每个数只多占 **`8 ÷ 16 = 0.5 bit`**（总计 `4.5 bit`），既省体积，又因为带有 3 位尾数，比只能按 2 的幂次缩放的 `E8M0`（如 MXFP4）更精确。
2. **第二级：整层全局尺子（`s_global`，`FP32`）**——既然每 16 个数都有尺子了，为什么还要第二级？因为 **`FP8 (E4M3)` 自己也有量程天花板**（最大只能存到 `448`，见 [第三篇]({{< relref "/posts/edge-inference/03-quantization-onnx-tensorrt/index.md" >}})）。如果某层激活里蹦出一个 `5000`，对应的微块尺子需要 `5000 / 6 ≈ 833`，FP8 根本装不下。于是最外层再套一把整层共用的 `FP32` 全局尺子 `s_global`（整层只花 4 字节，在校准阶段由真实样本激活最大值算出），先把整层数值统一缩放进 FP8 尺子装得下的区间里。

真正把一个 FP4 数值还原回真实浮点数时，就是连乘两把尺子：

$$
x \approx q_{\mathrm{FP4}} \times s_{\mathrm{block,FP8}} \times s_{\mathrm{global,FP32}}
$$

在 ONNX 图里，把 ModelOpt 导出的 `TRT_FP4QDQ` 节点拆成这种“先对微块尺子反量化，再对 FP4 数据反量化”的两级 `DequantizeLinear` 结构，就是日志里常看到的 **2DQ（Two-level Dequantize）转换**。

而理解本次 Bug 的钥匙，就在这把整层总倍率 `s_global` 上：在 `pi05_libero` 导出的推理图里，Gemma 2B 共有 17 层 MLP（`layers.0..16`；最后一层 `layers.17` 只需算到 KV Cache 交给 Action Expert，其 MLP 不会导进推理图），它们的激活分布差异很大，`s_global` 从第 8 层的 **`0.01235`** 一路跨到第 16 层的 **`3.28869`**，**相差足足 266 倍**。一旦哪一层套错了别人家的总倍率，输出幅值瞬间就会缩水几十倍，或者冲破 FP16 上限（`65504`）变成 `+inf`。

### 2.3 排查工具：什么是假量化（Fake Quantization）？

**假量化**干的事很直接：它留在 PyTorch 里跑，权重和激活依然按 `FP16` 存、按 `FP16` 算（完全不提速，反而更慢），只是在每个算子计算之前，顺手把数值按 NVFP4 的规则“四舍五入截断到 16 个编码，再乘回 FP16”走一遍过场。

它在排错时的价值在于**把问题一刀切两半**：
- 如果连 PyTorch 假量化都掉精度，说明是 **4-bit 算法本身扛不住** 或 **校准数据 / 参数算歪了**，不用去怪 TensorRT；
- 如果假量化精度高达 `0.999+`，一编成 `.engine` 就跌到 `0.67`，那就说明算法和校准都没问题，故障一定出在 **ONNX 2DQ 导出** 或 **TensorRT 编译执行** 这一段。

### 2.4 编译器底座：Myelin 算子融合、内核缓存哈希与 CUDA Graph

最后把 TensorRT 后端里直接关系到本次 Bug 和绕过方案的三个机制拆开讲清：

#### ① Myelin 算子融合：为什么把 3 步焊成 1 步？

你在 ONNX 里看到的是一张“计算流程图”（先矩阵乘 `Fc`，再逐元素乘 `Mul`，再动态量化 `Dyna`）；TensorRT 内部负责把这张图翻译成 GPU 机器码（CUDA 内核 / kernel）的闭源图编译后端，叫 **Myelin**。

理解它为什么爱做融合，只要看 GPU 里放数据的两个地方：
- **大仓库（显存 / 统一内存）**：容量大（64 GB），但来回搬运数据很慢；
- **工作台（片上寄存器 / 缓存）**：紧挨着计算单元，速度极快，但只能暂存手头正在算的一小块数。

在 Gemma 2B 里，每一层 MLP 中间那张激活张量足足有 **`32 MB`**。
- **不融合（跑 3 个独立算子）**：算完 `Fc` 把 `32 MB` 搬回显存 → 跑 `Mul` 重新读上工作台、乘完再搬回显存 → 跑 `Dyna` 再读上来量化。算术本身极快，**大部分时间都浪费在来回搬运这 `32 MB` 上**。
- **算子融合（尾融合 / Epilogue Fusion）**：Myelin 把这 3 步直接写进同一个 GPU 函数（名字叫 `__myl_FcMulDyna`）——矩阵乘刚在工作台上算出一小块结果，**趁它还在手边、还没写回显存，顺手就地做完 `Mul` 和 `Dyna` 量化**，只把压成 4-bit 的小结果写回显存。中间那 `32 MB` 压根不落地，速度因此大幅提升。

#### ② 内核缓存哈希：为什么会“17 层串台”？

编译 `.engine` 时，Gemma 2B 有 17 层结构完全一样的 MLP（形状都是 `[1, 976, 2048] -> [1, 976, 16384]`）。如果每一层都从头把刚才那段 GPU 代码重新编译、调优一遍，构图时间会慢得离谱。

于是 Myelin 维护了一个**编译缓存字典**：
- 每编完一层，根据这一层的形状、数据类型、算子组合等特征算出一串十六进制编号（比如 `0x8560934d...626d`）当作缓存 key，把生成的 GPU 机器码存进去；
- 下一层来的时候先算编号，如果缓存里已经有了，直接复用现成的机器码。

**前提是：任何被直接写死在机器码里的常量，都必须参与哈希计算。** 为了提速，Myelin 把每一层独有的缩放比常数 `epilogue_scale` 硬编码进了 `__myl_FcMulDyna` 的机器码，但在算缓存编号时漏掉了它——结果 17 层虽然常数差了几百倍，算出的编号却完全一致，后编译的层覆盖了前面层的缓存，运行时 17 层全部套用了同一份错的机器码。

#### ③ CUDA Graph：为什么关掉它会多花 `25–30 ms`？

把一次推理想象成“CPU 派活，GPU 干活”：跑一次 `pi05_libero`（视觉 + 18 层语言模型 + 10 步去噪循环），总共要让 GPU 执行**几百上千个小 kernel**。
- **不开 CUDA Graph（逐个派活）**：CPU 喊一声“跑第 1 个 kernel”→ 发指令给 GPU → GPU 干完（可能只要几微秒）→ CPU 再发下一个……许多小算子自己干活的时间还没 CPU 派活的开销长，GPU 大量时间都在等下一条指令。上千次调度间隙攒下来，在 Thor 上大约会白白多花 **`25–30 ms`**。
- **开了 CUDA Graph（提前录成整包执行图）**：热身跑第一遍时，TensorRT 把这上千个 kernel 的顺序和参数录制成一张静态执行图交给 GPU 驱动。以后每次推理，CPU 只需下发**一条指令**，GPU 自己一口气连着跑完，几乎消除了 CPU 调度空档。

这也正好解释了第 5 章为什么方案 A（`--markDebug`）会慢 `30 ms`：把中间张量标成 debug 输出打破了“整包录制”的前提，TensorRT 只能禁掉 CUDA Graph、退回逐个派活，延迟立刻从 `60 ms` 涨到 `90.9 ms`（关于 GPU 内部存储层级、SM/Tensor Core、算子融合与 CUDA Graph 捕获/回放的完整前置原理，详见 [第二篇｜GPU 执行机制与 CUDA Graph 前置基础]({{< relref "/posts/edge-inference/02-gpu-execution-and-cuda-graph/index.md" >}})）。

---

## 3. 六步控制变量排查：从现象一路收敛到编译器哈希冲突

概念补齐后，回到我们面临的问题：纯 FP8 正常（`0.99958`），开了 `--enable_llm_nvfp4` 却暴跌（合成图 `-0.5866`、真图 `0.6764`）。面对这么长的工具链，最忌讳靠猜。下面这张图是整个排查过程中一步步做减法的决策路径：

{{< figure src="./debug-elimination-tree.svg" link="./debug-elimination-tree.svg" class="paper-figure-light" alt="Jetson Thor T4000 NVFP4 精度暴跌六步控制变量排查决策树：左侧主排查链路从初始现象依次经过真图复测、纯 FP8 对照、PyTorch 假量化、121 层权重反算与单层 TRT 验证、18 层逐层输出对比、全引擎 69 个 Dyna 核哈希扫描，直至锁定 17 层 MLP __myl_FcMulDyna 缓存哈希冲突；右侧绿色列标注每一步排除掉的嫌疑项。" >}}

*图 2：六步控制变量排查路线。每走一步只改变一个变量，右侧绿色框记录该步排除了哪些嫌疑。*

### 第 1 步：检查权重完整性 + 换真实 LIBERO 抽检 5 帧

一开始在随机合成图上测出 `-0.5866` 时，最自然的怀疑是：权重有没有漏加载？或者是不是随机噪点图属于分布外输入，把校准过的量化层打懵了？

先查了权重加载，`MISSING=0`，参数全部对应。接着换用真实 LIBERO 数据集（`episode 0` 的第 `0 / 40 / 80 / 120 / 160` 帧），固定同一份 `golden_noise.npy` 与 PyTorch BF16 逐帧对账：

```text
Frame   0 | Cosine Sim = +0.685165 | MAE = 0.2160 | PT=[-1.61, 0.19] TRT=[-0.97, 0.34]
Frame  40 | Cosine Sim = +0.664517 | MAE = 0.1426 | PT=[-0.60, 1.05] TRT=[-0.90, 1.05]
Frame  80 | Cosine Sim = +0.713801 | MAE = 0.1531 | PT=[-0.93, 1.04] TRT=[-0.95, 1.04]
Frame 120 | Cosine Sim = +0.849081 | MAE = 0.2592 | PT=[-0.95, 1.43] TRT=[-0.91, 0.56]
Frame 160 | Cosine Sim = +0.469287 | MAE = 0.2090 | PT=[-0.39, 1.04] TRT=[-0.96, 1.05]
```

**结论**：5 帧均值只有 `0.6764`（`MAE 0.196`），每帧都严重偏离。排除权重漏载与单帧偶发，合成图 `-0.5866` 只是分布外输入叠加了底层故障。

### 第 2 步：关掉 `--enable_llm_nvfp4`，测纯 FP8 对照

用 **同一份权重、同一套 19 集 LIBERO 校准集、同一个 `build_engine.sh`**，唯一改动是不传 `--enable_llm_nvfp4`，编出一个纯 FP8 引擎：

- 单帧余弦相似度 **`0.99975`**（`MAE 0.00746`）；
- 扩展到 10 帧 LIBERO（第 `0..180` 帧），均值 **`0.99958`**（最低 `0.99944`，`MAE 0.01025`），总延迟 `75.81 ms`（模型 `70.74 ms` / `13.19 FPS`）。

**结论**：预处理、OpenPi 代码、基础校准流程和 TensorRT 的 FP8 主干全都是健康的，问题被干净地圈定在 **NVFP4 支路** 上。

### 第 3 步：在 PyTorch 里直接跑 `FP8 + NVFP4` 假量化

用第 2.3 节说的假量化来切开“算法/校准”与“导出/编译”：校准完不导出 ONNX、不进 TensorRT，直接在 PyTorch 里带着 `FP8 + NVFP4` 假量化器跑同一批 5 帧真实 LIBERO 画面：

```text
FakeQuant Frame   0 | Cosine Sim = +0.999168 | MAE = 0.0139
FakeQuant Frame  40 | Cosine Sim = +0.999547 | MAE = 0.0102
FakeQuant Frame  80 | Cosine Sim = +0.999286 | MAE = 0.0115
FakeQuant Frame 120 | Cosine Sim = +0.999468 | MAE = 0.0159
FakeQuant Frame 160 | Cosine Sim = +0.999480 | MAE = 0.0101
```

5 帧均值 **`0.99939`**（`MAE 0.0123`），几乎与原版 BF16 贴平。

**结论**：ModelOpt 的校准和 NVFP4 4-bit 算法本身没毛病。故障一定发生在 **导出 ONNX（2DQ）之后，到 TensorRT `10.16.1.11` 编译执行之间**。

### 第 4 步：反算 ONNX 全部 121 层权重 + 单拆一层 MLP 编 TRT

继续检查 ONNX 文件和单算子执行：
1. 写脚本把 `model_fp8_nvfp4.onnx` 里全部 **121 个 NVFP4 权重张量**按 2DQ 规则手工反量化回 FP32，逐个和 PyTorch 原始权重算余弦相似度——结果 **121 层全部 `>= 0.99`，异常层数为 0**。
2. 把 Gemma 2B 里的单个 MLP 子图（分别拆了 `L0 / L1 / L14 / L15 / L16`）单独抠出来，喂真实前向激活编成迷你 TensorRT 引擎跑——结果 **每一层单跑都正常**：余弦 `0.985–0.996`，输出模长比（`norm_ratio`，即 TensorRT 输出向量的 L2 范数除以参考输出的 L2 范数，理想值接近 `1.0`）稳定在 `0.99–1.02`，没有一个 NaN 或 Inf。

这一步给出了最反直觉、也最关键的线索：**同一层 MLP，单独编进 TensorRT 引擎是准的；把它和别的层一起放进整网引擎，它就坏了。** 这直接把矛头指向了“跨层编译干扰”。

### 第 5 步：18 层 Prefix 逐层输出对比

把整网从 SigLIP 到 Gemma 2B 全部 18 层（`L0..L17`）的中间输出标出来，逐层对比 `TRT FP8+NVFP4` 和 `PyTorch FP16` / `TRT 纯 FP8`：

- **SigLIP 视觉输出**：余弦 `0.99996`（正常）
- **Gemma `L0` 输出**：余弦 `0.9988`（正常）
- **Gemma `L1` MLP 输出**：幅度突然缩水 34%，`norm_ratio` 跌到 **`0.658`**（而第 4 步把这同一个 `L1 MLP` 拆出来单跑时，`norm_ratio` 是 `1.0206`）
- **Gemma `L15` MLP 输出**：误差越滚越大，幅值反常放大 **`4.35×`**，余弦跌至 `0.247`
- **Gemma `L16` MLP 输出**：数值冲破 FP16 上限，出现 `[-29824, +inf]`（8 个 `+inf`）
- **Gemma `L17` `v_proj`**：被前层传进来的 Inf 污染，余弦塌成 `-0.0037`

### 第 6 步：扫描全引擎 69 个 `TRT_FP4DynamicQuantize` 核的哈希

为什么 `L1 MLP` 单跑是 `1.0206`，放进整网就成了 `0.658`？打开 `trtexec --exportLayerInfo` 生成的 `model_fp8_nvfp4.engine_layers.json`，把引擎里所有包含 `Dyna`（对应 `TRT_FP4DynamicQuantize` 动态量化）的层和它们的 `TacticName`（Myelin 内核名 + 缓存哈希）全扫了一遍，问题一下子就清楚了：

- 全网一共 **69 个** `TRT_FP4DynamicQuantize` 节点；
- 其中 **50 个**各自拥有独一无二的 `__myl_Dyna_0x...` 哈希（另有 `L7` 和 `L15` 的 2 个节点共用哈希，查了一下它们的校准 `s_global` 恰好同为 `0.01440`，本来就该一样）；
- 唯独 Gemma 2B 全部 **17 层 MLP（`layers.0..16`）**——它们的 `s_global` 跨度高达 `266×`（从 `0.01235` 到 `3.28869`）——却被 Myelin 全部融成了同一个核名、同一个哈希：

```text
count=17 | __myl_FcMulDyna_0x8560934d59327f7468366f355d93626d_tensorop128x128_cga1x1_sm1_acc_float_tile_k_count_4_gemm
```

为了进一步确认，我们把 **3 个彼此完全没有数据连接** 的真实 MLP（`L00`、`L01`、`L16`）塞进同一个独立引擎里跑了一遍：
- 不干预时，3 层又撞成同一个 `__myl_FcMulDyna` 哈希，最后覆盖缓存的 `L16` 是准的（`norm_ratio = 0.9942`），而 `L00` 幅值缩水 **`18.7×`**（`0.0535`），`L01` 缩水 **`28.8×`**（`0.0347`）；
- 只加 `mark_debug` 打断融合后，3 层立刻各自恢复为 `0.9961 / 0.9958 / 0.9942`。

### 顺手记下：排查中证伪的 5 个常见猜测

排错时我们也绕过几个弯，列在这里供遇到类似问题的同行直接跳过，不必重复验证：

1. **`.onnx.data` 超过 `4 GiB`（`4.9 GB`）导致 32 位偏移截断**：做过权重偏移 `< 4 GiB` 与 `> 4 GiB` 的 A/B 对照，结果完全一致（`0.9818`），不是文件大小的问题。
2. **动态量化输入超出校准 `amax` 溢出 NaN**：把真实的 `L16` 极值激活（`[-7300, +516]`）直接喂进单层 `TRT_FP4DynamicQuantize`，它会正常饱和截断，不会冒出 NaN/Inf。
3. **`cuda_tile` 融合核（`Add+RMSNorm+Dyna`）异常**：关掉所有 `cuda_tile` 融合后，`L1 MLP` 依然复现 `norm_ratio = 0.705`。
4. **调低 `builder_optimization_level` 能不能避开？** 实测都不行：`opt_level = 2` 照样触发一模一样的 `__myl_FcMulDyna` 哈希冲突（`norm_ratio = 0.0200`）；`opt_level = 0` 更惨，会撞上 TRT 10.16 另一个 `__mye...dual_gemm_fused_kdag` 输出全零的 Bug。
5. **在 `Mul` 和 `TRT_FP4DynamicQuantize` 中间硬塞一个 `Cast(FP16 -> FP32)` 能不能拦住融合？** 拦不住——Myelin 连 `Cast` 一起焊进了 `__myl_FcMulCastDyna`（哈希 `0x87705e2c1dc906edaf91b7f681424e76`），照样发生 50 倍串台（`norm_ratio = 0.0191`）。

---

## 4. 根因剖析：Myelin 漏算的到底是什么？

### 4.1 `__myl_FcMulDyna` 尾融合与漏算的 `epilogue_scale`

先看清 Gemma 2B 每一层 MLP 的结构：它用的不是传统“两层线性层夹一个激活函数”的普通 MLP，而是 **带门控的 GeGLU MLP**——共有 `gate_proj`、`up_proj`、`down_proj` 三个大矩阵。输入 `x`（`[1, 976, 2048]`）同时送进两条平行支路：左路 `gate_proj + GELU` 像 16384 个动态阀门，右路 `up_proj` 负责把特征升维到 16384，两路逐元素相乘后再交给 `down_proj` 降回 2048 维。

{{< figure src="./gemma-geglu-mlp-structure.svg" link="./gemma-geglu-mlp-structure.svg" class="paper-figure-light" alt="Gemma 2B 每层 GeGLU 门控 MLP 结构与 NVFP4 尾融合位置示意图：输入 x [1,976,2048] 分成左路 gate_proj 加 GELU 与右路 up_proj，逐元素相乘得到 32 MB 中间张量 [1,976,16384]，经 TRT_FP4DynamicQuantize 动态量化后进入 down_proj；红色虚线框标出 Myelin __myl_FcMulDyna 尾融合区。" >}}

*图 3：Gemma 2B 每层 GeGLU 门控 MLP 的完整数据流、32 MB 中间张量以及 Myelin `__myl_FcMulDyna` 尾融合区域。*

聚焦图 3 红框里的后半段计算，其实就三步：

1. 先算 `up_proj` 的 NVFP4 矩阵乘，它有一个输出反量化缩放因子 \(\alpha_{\mathrm{fc}, i} = s_{x,\mathrm{up},i} \cdot s_{w,\mathrm{up},i}\)；
2. 和左侧激活支路逐元素相乘：`mul_out = gelu(gate_proj(x)) * up_out`；
3. 把 `mul_out` 送进 `TRT_FP4DynamicQuantize(mul_out, s_dyna)`，按本层的全局尺子 \(s_{\mathrm{dyna}, i}\) 量化成 FP4，喂给下一层的 `down_proj`。

对于 Gemma 2B 来说，MLP 中间宽度高达 `N = 16384`，976 个 token 算完这一步中间张量就有 `32 MB`。为了省掉这 32 MB 显存的一写一读，Myelin 把上面三步合并成一个 GEMM 尾融合核 `__myl_FcMulDyna`，并在代数上把乘完又除的两个缩放常数折叠成一个尾融合常量，直接硬编码进内核二进制里：

$$
\mathrm{epilogue\_scale}_i = \frac{\alpha_{\mathrm{fc}, i}}{s_{\mathrm{dyna}, i}} = \frac{s_{x,\mathrm{up},i} \cdot s_{w,\mathrm{up},i}}{s_{\mathrm{dyna}, i}}
$$

**Bug 就出在缓存键计算上**：Myelin 把 \(\mathrm{epilogue\_scale}_i\) 写死了在编译好的 GPU 二进制里，却在计算内核缓存哈希时 **忘了把这个常量放进缓存键（cache key）**。

于是，17 层形状完全一致（`[1, 976, 2048] -> [1, 976, 16384]`）的 Gemma MLP 算出了同一个哈希值，全部共用了最后写入缓存那一层的内核二进制。其它任意一层 \(i\) 的输出幅值，在运行时都被悄悄乘上了一个错误系数：

$$
\frac{\alpha_{\mathrm{fc},\mathrm{last}} / s_{\mathrm{dyna},\mathrm{last}}}{\alpha_{\mathrm{fc},i} / s_{\mathrm{dyna},i}}
$$

{{< figure src="./fcmuldyna-hash-collision.svg" link="./fcmuldyna-hash-collision.svg" class="paper-figure-light" alt="TensorRT 10.16 Myelin __myl_FcMulDyna 缓存哈希冲突机理与 gateup_proj 绕过结构对比：上半部分展示原版分离 gate_proj 和 up_proj 时，17 层 MLP 因 epilogue_scale 未进入缓存哈希而全部撞成同一个内核；下半部分展示合并为 gateup_proj 加 Slice 后，输出分叉自然阻止 FcMulDyna 尾融合，17 层退回各自独立哈希的 __myl_Dyna 且保留 CUDA Graph。" >}}

*图 4：上半部分为原版结构触发 `__myl_FcMulDyna` 哈希冲突的机理；下半部分为采用 `gateup_proj + Slice` 绕过后的执行结构。*

### 4.2 四组零权重纯合成实验交叉验证

为了向 NVIDIA TensorRT 团队证明漏进哈希键的 **精确表达式就是** \(\alpha_{\mathrm{fc}} / s_{\mathrm{dyna}}\)（而不仅仅是 \(s_{\mathrm{dyna}}\)），我们写了一个不依赖任何模型权重的最小 ONNX 生成脚本（见第 6.1 节），在单张引擎里放两条完全独立、形状为 `M=976, K=2048, N=16384` 的合成 NVFP4 分支，在 TensorRT `10.16.1.11` 上跑了 4 组对照：

| 实验组 | `up_scale`（控制 \(\alpha_{\mathrm{fc}}\)） | `s_dyna` | 两路 \(\alpha_{\mathrm{fc}}/s_{\mathrm{dyna}}\) 比值 | `FcMulDyna` 层数 | `branch_0` `norm_ratio` | `branch_1` `norm_ratio` | 验证结论 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `1_BUG_DIFF_S_DYNA` | `(1.00, 1.00)` | `(0.05, 2.50)` | 差 `50×` | 2（同哈希） | **`0.0200`**（缩水 50×） | `1.0013` | 复现主现象：分支 0 误用了分支 1 的常量 |
| `2_BUG_DIFF_ALPHA_FC` | `(2.00, 0.04)` | `(0.10, 0.10)` | 差 `50×` | 2（同哈希） | **`0.0200`**（缩水 50×） | `1.0010` | 即使 `s_dyna` 完全相同，只要 `alpha_fc` 差 50× 照样复现 |
| `3_CONTROL_EQUAL_RATIO` | `(0.05, 2.50)` | `(0.05, 2.50)` | 相等（`1:1`） | 2（同哈希） | **`1.0011`** | **`0.9961`** | 两者分别差 50× 但比值相等时，共用哈希也能算准——确认漏算的是比值 |
| `4_WORKAROUND_MARK_DEBUG` | `(1.00, 1.00)` | `(0.05, 2.50)` | 差 `50×` | `0`（退回 `__myl_Dyna`） | **`1.0008`** | **`1.0011`** | 阻止融合后两路均恢复正常 |

这四组实验直接确认了：不是 `s_dyna` 单独漏了，而是折叠后的商 \(\alpha_{\mathrm{fc}} / s_{\mathrm{dyna}}\) 整体没有进缓存键。另外我们也顺手验证了不触发 GEMM 尾融合的情况（例如把宽度缩到 `N = 4096`，或退回独立的 `__myl_Dyna` / `__myl_MulDyna`）：每层都能拿到各自独立的哈希，输出 `norm_ratio = 1.0006`。

### 4.3 为什么官方 T5000（`0.9946`）和旧版 JetPack `7.1`（`0.987`）没撞上？

既然脚本和模型都一样，为什么官方在 T5000 上报了 `0.9946`，此前同款 T4000 在旧版 JetPack `7.1` 上也能跑到 `0.987`？目前来看主要有两个可能原因：

1. **TensorRT 版本差异**：旧版 JetPack `7.1` 基线用的是早期 TensorRT `10.x`（`10.13`–`10.15` 阶段），官方早先测出 `0.9946` 时大概率也是更早的版本，当时还没引入 `10.16.1.11` 中 `__myl_FcMulDyna` 的这个缓存哈希回归 Bug。
2. **GPU SM 数量不同导致 Myelin 战术选核（tactic selection）不同**：即便两边都跑同一个 `26.05-py3`（TRT `10.16.1.11`）容器，Myelin 的算子融合决策与内核选型也和硬件 SM 数量强相关。官方基准跑在 **T5000（2560 CUDA 核）** 上，而我们跑在 **T4000（1536 CUDA 核）** 上——T4000 的自动调优刚好选进了带 Bug 的 `__myl_FcMulDyna` 融合战术，而 T5000 可能选了另一种未融合或其他形态的战术。（注：第二点属于基于编译机制的合理推测，目前手里没有同镜像的 T5000 真机，尚未直接实测证实。）

---

## 5. 绕过方案对比与 Thor T4000 全方案实测

上游编译器 Bug 已经提给 NVIDIA（[NVIDIA/TensorRT#5012](https://github.com/NVIDIA/TensorRT/issues/5012)），但在新版 TensorRT 发布之前，板子上的模型还得跑起来。我们验证了两种绕过思路，性能差距比想象中大得多。

### 5.1 方案 A：`trtexec --markDebug`（验证好用，上线太慢）

最省事的办法是不改导出代码、不重导 ONNX，只在 `trtexec` 编译时加上 `--markDebug`，把 Gemma 2B 全部 17 层 MLP 的 `Mul` 输出张量（`/layers.0/mlp/Mul_output_0` 到 `/layers.16/mlp/Mul_output_0`）标记为调试输出。TensorRT 为了把这 17 个中间张量留下来供外部读取，就没法把 `Mul` 和后面的动态量化融进 `__myl_FcMulDyna`。

实测精度确实立刻回来了：**真实 LIBERO 10 帧均值余弦跳回 `0.99942`（最低 `0.99918`），合成图跳回 `+0.99722`**。

但它带出了一个很致命的副作用：TensorRT 运行时只要发现引擎里挂着 debug tensor，就会直接拒绝录制 CUDA Graph（报错 `this TRT engine is not stream capturable`）。少了 CUDA Graph 兜底，单次推理总延迟从 `58 ms` 一路飙到 **`90.90 ms`（`11.00 FPS`）**——比纯 FP8（`75.81 ms`）还要慢 `15 ms`，上 4-bit 就完全失去意义了。

### 5.2 方案 B：`gateup_proj + Slice` 融合（精度和速度两头保住）

怎么才能 **既让 Myelin 生成不了 `__myl_FcMulDyna`，又不触发 `--markDebug` 禁掉 CUDA Graph**？

转机就在 `pytorch_to_onnx.py` 自己身上。翻源码时会发现，脚本本来就已经为 Action Expert 实现了一套 `_install_fused_mlp_forward`：把原本分开的 `gate_proj` 和 `up_proj` 两个线性层权重在输出维拼接成一个大线性层 `gateup_proj`，算完一次 GEMM 后接一个 `Slice` 切成 `gate` 和 `up` 两半，再做 `Gelu(gate) * up`。

之前脚本只对 Action Expert 用了这招，没对 Gemma 2B 语言主干开。把它复用到 Gemma 2B 18 层 MLP（仅在 `precision == "fp8"` 且开启 `enable_llm_nvfp4` 时生效，不动 FP16 和纯 FP8 路径）之后，同时带来了三个直接效果（见图 4 下半部分）：

1. **自然避开 Bug**：合并后的计算图变成 `gateup_proj(x) -> Slice -> Gelu(gate) * up -> down_proj`。`gateup_proj` 的输出后面跟着 `Slice` 分叉，不再满足“单个 `up_proj` 矩阵乘紧贴 `Mul + DynQ`”的匹配模板，Myelin 不会再生成 `__myl_FcMulDyna`，17 层全部退回按各自 `s_global` 独立哈希的 `__myl_Dyna`；
2. **保住 CUDA Graph**：整个图完全是标准推理算子，没有任何 debug tensor，运行时正常完成 CUDA Graph 捕获；
3. **顺带省显存、省 GEMM**：导出前删掉原 `gate_proj / up_proj` 省了约 `2.1 GB` 内存，推理期也减少了 17 次独立矩阵乘启动开销。

### 5.3 五组方案端到端实测对比（精度 / 延迟 / 功耗 / 温度）

把五组方案在同一块 Thor T4000（64GB, JetPack `7.2.2`, TensorRT `10.16.1.11`）上全部测完并统计功耗与温度，结果摆在图 5 和下表里：

{{< figure src="./thor-t4000-fix-benchmark.svg" link="./thor-t4000-fix-benchmark.svg" class="paper-figure-light" alt="Thor T4000（64GB，TensorRT 10.16.1.11）修复前后全方案实测对比双栏图：左栏对比真实 LIBERO 10 帧平均余弦相似度，未修版跌至 0.6764，markDebug 恢复至 0.99942，gateup_proj 修复版达 0.99938，纯 FP8 为 0.99958；右栏对比端到端总延迟与稳态功耗，BF16 为 158.3 ms，markDebug 因禁用 CUDA Graph 退化至 90.9 ms，纯 FP8 为 75.8 ms / 62.1 W，gateup_proj 修复版降至 63.5 ms / 57.5 W。" >}}

*图 5：Thor T4000（64GB, TRT `10.16.1.11`）各方案在 LIBERO 真实帧上的精度（左）与延迟 / 功耗（右）对比。*

| 推理方案 | 总延迟 (ms) | 模型延迟 (ms) | 帧率 (FPS) | CUDA Graph | LIBERO 10 帧余弦 | 合成图余弦 | 均 MAE | 引擎体积 | 稳态功耗 / GPU 温度 | 定位 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| PyTorch BF16 | `158.28`（合 `153.32`） | `150.10` | `6.32` | — | `1.00000` | `1.00000` | `0` | `7.0 GB` | ~45 W / ~61 °C | 原版精度基准 |
| TRT 纯 FP8 | `75.81`（130 runs `75.75`） | `70.74` | `13.19` | 支持 | `0.99958`（单帧 `0.99975`） | — | `0.01025` | `3.5 GB` | `62.1 W` / `62.6 °C` | 稳定备选 |
| TRT `FP8+NVFP4`（未修） | `57.93`（合 `57.16`） | `52.55` | `17.26` | 支持 | `0.67640`（5 帧） | `-0.58663` | `0.19600` | `2.7 GB` | — | 触发 `#5012` Bug |
| TRT `FP8+NVFP4`（`--markDebug`） | `90.90` | `85.02` | `11.00` | 不支持 | `0.99942` | `+0.99722` | `0.01329` | `2.7 GB` | `46.6 W` / `57.9 °C` | 仅作根因验证 |
| **TRT `FP8+NVFP4`（`gateup` 修复版）** | **`63.54`**（合 `59.58`） | **`58.55`** | **`15.74`**（合 `16.78`） | **支持** | **`0.99938`**（最低 `0.99925`） | **`+0.99852`** | **`0.01413`** | **`2.7 GB`** | **`57.5 W` / `60.9 °C`** | **推荐部署方案** |

这套 `gateup_proj` 方案把关键指标全部保住了：
- **精度**：10 帧真实 LIBERO 均值 **`0.99938`**（范围 `0.99925`–`0.99956`，`MAE 0.01413`，`MaxErr 0.12317`），合成图 `+0.99852`，和 PyTorch 假量化的理论上限 `0.99939` 几乎一致；
- **速度与体积**：真机口径 `63.54 ms`（`15.74 FPS`，连续 158 轮压力测试均值 `63.65 ms`），比原版 PyTorch BF16 快 `2.49×`，比纯 FP8 省下 `12.3 ms` 且体积从 `3.5 GB` 压到 `2.7 GB`；
- **能效**：稳态功耗 `57.5 W`（峰值 `58.1 W`）、GPU 温度 `60.9 °C`（峰值 `62.6 °C`），比纯 FP8 的 `62.1 W` 还低 `4.6 W`（4-bit 权重减少了显存搬运量，整机功耗也随之降了下来）。

---

## 6. 复现工具、引擎审计命令与上游追踪

### 6.1 零依赖最小复现脚本（约 1 分钟跑完）

如果你手头有支持原生 FP4 的 NVIDIA Blackwell 显卡（Jetson Thor 或 RTX 50 系列），装有 TensorRT `10.16.1.11`（或者想验证 NVIDIA 后续新版 TensorRT 是否已经修掉这个问题），可以直接下载我们提交给上游的独立复现脚本（不需要下载任何模型权重或数据集）：

- 脚本下载：[点击下载 repro_trt_fcmuldyna_bug.py](./repro_trt_fcmuldyna_bug.py)

直接运行：

```bash
python3 repro_trt_fcmuldyna_bug.py
```

脚本会在内存中构造 4 组纯合成双分支 ONNX 图并调用 TensorRT 编译运行，复现时会在 `1_BUG_DIFF_S_DYNA` 和 `2_BUG_DIFF_ALPHA_FC` 里看到 `branch_0` 的 `norm_ratio` 精准跌成 `0.0200`（50× 缩水），而在 `3_CONTROL_EQUAL_RATIO` 和 `4_WORKAROUND_MARK_DEBUG` 中两路都稳定在 `1.00` 附近。

### 6.2 一行命令审计你自己的 NVFP4 引擎

如果你在 Jetson Thor 或 RTX 50 系上用 TensorRT `10.16` 跑别的带 SwiGLU / GeGLU MLP 的 NVFP4 模型（不仅限于 OpenPi，任何大宽度 `gate/up -> Mul -> down` 结构都有可能命中），建议编译时加上 `--exportLayerInfo=model_layers.json`，然后用下面这行命令扫一下有没有多层共用同一个 `Fc*Dyna` 哈希：

```bash
python3 -c '
import json, sys
from collections import defaultdict
data = json.load(open(sys.argv[1]))
by_tactic = defaultdict(list)
for l in data["Layers"]:
    t = l.get("TacticName", "")
    if "Dyna" in t:
        by_tactic[t].append(l.get("Name", ""))
for t, ns in sorted(by_tactic.items(), key=lambda x: -len(x[1])):
    if len(ns) > 1:
        print(f"count={len(ns):2d} | {t} | sample={ns[:3]}")
' /path/to/model_layers.json
```

只要看到 `FcMulDyna` 或 `FcMulCastDyna` 的 `count > 1`，并且这些层的校准缩放因子并不相等，就可以直接确认踩中了同一个编译器 Bug，用“合并 `gateup_proj + Slice`”即可在不丢 CUDA Graph 的前提下绕开。

### 6.3 上游 Issue 与 PR 链接

本次定位和修复已经全部回馈上游社区，方便后续跟踪官方正式修复版本：

- **TensorRT 编译器 Bug Issue**：[NVIDIA/TensorRT#5012](https://github.com/NVIDIA/TensorRT/issues/5012)（含 4 组合成对照结果与最小复现脚本）
- **Jetson AI Lab 部署脚本修复 PR**：[jetson-ai-lab/jetson-ai-lab#1](https://github.com/jetson-ai-lab/jetson-ai-lab/pull/1)（含 `gateup_proj` 绕过与 64GB Thor 导出 OOM 修复）

---

## 专栏系列导航

- **所属专栏**：[端侧算力芯片与推理加速（专题目录）]({{< relref "/posts/edge-inference/_index.md" >}})
- **第一篇**：[端侧推理算力前置基础：FLOPs、TOPS、内存带宽与统一内存]({{< relref "/posts/edge-inference/01-compute-basics/index.md" >}})
- **第二篇**：[GPU 执行机制与 CUDA Graph 前置基础：从显存层级、SM/Tensor Core、算子融合到静态执行图]({{< relref "/posts/edge-inference/02-gpu-execution-and-cuda-graph/index.md" >}})
- **第三篇**：[端侧推理加速入门：从 PyTorch BF16 到量化、ONNX 与 TensorRT]({{< relref "/posts/edge-inference/03-quantization-onnx-tensorrt/index.md" >}})
- **第四篇**：[VLA 端侧量化实战与 OpenPi 编译踩坑：从 Jetson 环境、校准漂移到脚本精读]({{< relref "/posts/edge-inference/04-openpi-thor-quantization-practice/index.md" >}})
- **第四篇（本文）**：Jetson Thor 升级 TensorRT 10.16 后 NVFP4 精度暴跌：一次 64GB OOM 与 Myelin 编译器哈希冲突的完整排查
- **站内强相关**：[大模型显存优化：10 GB 内存零拷贝塞进 7 GB VLA 模型]({{< relref "/posts/model-memory-engineering/01-zero-copy-meta-loading/index.md" >}}) · [π₀ 的 KV cache 到底缓存了什么？]({{< relref "/posts/pi0-kv-cache/index.md" >}})
