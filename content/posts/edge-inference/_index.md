---
title: "端侧算力芯片与推理加速"
description: "面向具身智能与 VLA 模型的端侧推理芯片选型、硬件基础概念、量化加速与部署调研笔记。"
---

本专题记录具身智能与机器人端侧推理相关的硬件基础、量化编译链路、芯片调研与部署加速笔记。内容均整理自公开芯片规格、官方文档、开源工具链以及脱敏后的通用工程方法论。

## 系列目录与规划

- [第一篇｜端侧推理算力前置基础：FLOPs、TOPS、内存带宽与统一内存]({{< relref "/posts/edge-inference/01-compute-basics/index.md" >}})：补齐芯片调研必备的底层指标、CPU / GPU / NPU / MCU 分工、单位速查表、算力口径陷阱、Roofline 瓶颈直觉与内存架构差异。
- [第二篇｜GPU 执行机制与 CUDA Graph 前置基础：从显存层级、SM/Tensor Core、算子融合到静态执行图]({{< relref "/posts/edge-inference/02-gpu-execution-and-cuda-graph/index.md" >}})：从芯片规格书下钻到 GPU 物理执行，拆解显存金字塔、SM / Warp / CUDA Core 与 Tensor Core 分工、Kernel 派单生命周期、Thor 实测 Roofline 拐点手算，以及算子融合、CUDA Graph 捕获/回放机制、五大硬约束与 Nsight Systems 读图方法。
- [第三篇｜端侧推理加速入门：从 PyTorch BF16 到量化、ONNX 与 TensorRT]({{< relref "/posts/edge-inference/03-quantization-onnx-tensorrt/index.md" >}})：按工程落地顺序拆解原生 `PyTorch BF16` 为什么慢、Q/DQ 显式量化与 `FP8 (E4M3) = 448` 推导、`W8A16` vs `W8A8`、逐通道分工与 `ReLU` 重缩放融合、`NVFP4` 两级缩放、`ONNX` / Netron 读图，以及 `TensorRT` 离线编译五个阶段。
- [第四篇｜VLA 端侧量化实战与 OpenPi 编译踩坑：从 Jetson 环境、校准漂移到脚本精读]({{< relref "/posts/edge-inference/04-openpi-thor-quantization-practice/index.md" >}})：聚焦端侧落地实操，理清 ARM / JetPack / Docker 分层与监控，附纯 NumPy 迷你实验复现跨场景校准集漂移引发的 `±127` 削顶翻车及 `Cosine / MAE / Max` 三指标验收，并逐行拆解 `calibration_data.py` 与 `build_engine.sh` 的高频踩坑点。
- [第五篇｜Jetson Thor 升级 TensorRT 10.16 后 NVFP4 精度暴跌：一次 64GB OOM 与 Myelin 编译器哈希冲突的完整排查]({{< relref "/posts/edge-inference/05-thor-nvfp4-tensorrt-bug-hunt/index.md" >}})：在 64GB Thor T4000（JetPack `7.2.2` / TRT `10.16.1.11`）部署 `pi05_libero` `FP8 + NVFP4` 时先后遇到 64GB 导出 OOM 和精度暴跌（合成图 `-0.5866`、真实 LIBERO 仅 `0.6764`）。本文先修掉 OOM、从科学计数法补齐 FP4/NVFP4 与 Myelin 底层概念，再通过六步控制变量定位 `__myl_FcMulDyna` 17 层缓存哈希冲突，最后用 `gateup_proj + Slice` 融合在不丢 CUDA Graph 的前提下恢复 `0.99938` 精度与 `63.54 ms` 延迟（附零依赖复现脚本与上游 Issue / PR）。
- 第六篇（规划中）｜NVIDIA 端侧推理平台调研：Jetson AGX Thor（T5000 / T4000）、Jetson AGX Orin、DGX Spark（GB10）与独显工控机方案横向对比，梳理 JetPack / L4T / TensorRT 软件栈。
- 第七篇（规划中）｜国产具身智能与边缘推理芯片调研：地瓜机器人（S600 / S100）、华为昇腾（310P / 310B / MDC）、黑芝麻智能（华山 A2000 + 武当 C1200）等硬件规格、工具链与端侧适配评估。

## 按问题快速直达

| 如果你想查这个问题 | 直接跳到这篇文章 |
| --- | --- |
| 芯片规格书里的 `TOPS` / 稀疏口径 / 内存带宽怎么手算、怎么防坑？ | [第一篇｜端侧推理算力前置基础]({{< relref "/posts/edge-inference/01-compute-basics/index.md" >}}) |
| GPU 内部怎么算？什么是 Roofline 拐点、算子融合、CUDA Graph 捕获？Nsight 时间轴怎么看？ | [第二篇｜GPU 执行机制与 CUDA Graph 前置基础]({{< relref "/posts/edge-inference/02-gpu-execution-and-cuda-graph/index.md" >}}) |
| `Q/DQ` 是什么？`FP8` 为什么最大是 `448`？为什么权重逐通道、激活逐张量？`ReLU` 怎么融合？ | [第三篇｜量化、ONNX 与 TensorRT 入门]({{< relref "/posts/edge-inference/03-quantization-onnx-tensorrt/index.md" >}}) |
| Jetson 宿主机为何找不到 `nvcc`？换场景校准为何精度暴跌？OpenPi 官方编译脚本有哪些坑？ | [第四篇｜VLA 端侧量化实战与 OpenPi 踩坑]({{< relref "/posts/edge-inference/04-openpi-thor-quantization-practice/index.md" >}}) |
| 升级 TensorRT `10.16` 后 NVFP4 精度莫名暴跌、64GB Thor 导出 OOM 怎么排查与绕过？ | [第五篇｜Thor TensorRT 10.16 NVFP4 哈希冲突完整排查]({{< relref "/posts/edge-inference/05-thor-nvfp4-tensorrt-bug-hunt/index.md" >}}) |
| 16 GB 统一内存板子连 7 GB 模型都装不进去（启动 OOM）怎么办？ | [大模型显存优化｜10 GB 内存零拷贝加载实战]({{< relref "/posts/model-memory-engineering/01-zero-copy-meta-loading/index.md" >}}) |
| π₀ 的图文 Prefill 和多步动作去噪里，KV Cache 到底缓存了什么？ | [π₀ 的 KV cache 到底缓存了什么？]({{< relref "/posts/pi0-kv-cache/index.md" >}}) |

## 站内关联阅读

- [大模型显存优化与低内存部署]({{< relref "/posts/model-memory-engineering/_index.md" >}})（受限内存加载与端侧显存工程专栏）
- [π₀ 的 KV cache 到底缓存了什么？从 LLM 自回归到动作流匹配]({{< relref "/posts/pi0-kv-cache/index.md" >}})（算法层推理与多步去噪机制）
- [机器人真机部署踩坑]({{< relref "/posts/机器人真机部署踩坑/_index.md" >}})（真机工程排查系列）
