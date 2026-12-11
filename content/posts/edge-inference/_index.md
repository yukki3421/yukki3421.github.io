---
title: "端侧算力芯片与推理加速"
description: "面向具身智能与 VLA 模型的端侧推理芯片选型、硬件基础概念、量化加速与部署调研笔记。"
---

本专题记录具身智能与机器人端侧推理相关的硬件基础、量化编译链路、芯片调研与部署加速笔记。内容均整理自公开芯片规格、官方文档、开源工具链以及脱敏后的通用工程方法论。

## 系列目录与规划

- [第一篇｜端侧推理算力前置基础：FLOPs、TOPS、内存带宽与统一内存]({{< relref "/posts/edge-inference/01-compute-basics/index.md" >}})：补齐芯片调研必备的底层指标、CPU / GPU / NPU / MCU 分工、单位速查表、算力口径陷阱、Roofline 瓶颈直觉与内存架构差异。
- [第二篇｜端侧推理加速入门：从 PyTorch BF16 到量化、ONNX 与 TensorRT]({{< relref "/posts/edge-inference/02-quantization-onnx-tensorrt/index.md" >}})：按工程落地顺序拆解原生 `PyTorch BF16` 为什么慢、Q/DQ 显式量化与 PTQ 校准、`NVFP4` 两级缩放、`ONNX` 数据结构与 Netron 实图阅读，以及 `TensorRT` 离线编译的五个阶段。
- 第三篇（规划中）｜VLA 端侧推理负载拆解与编译踩坑清单：以公开的 OpenPi（π₀ / π₀.₅）部署流水线为例，拆解视觉编码、主干 Prefill 与动作专家多步去噪的计算特征，总结端侧编译 OOM、校准集分布漂移与算子适配排查流程。
- 第四篇（规划中）｜NVIDIA 端侧推理平台调研：Jetson AGX Thor（T5000 / T4000）、Jetson AGX Orin、DGX Spark（GB10）与独显工控机方案横向对比，梳理 JetPack / L4T / TensorRT 软件栈。
- 第五篇（规划中）｜国产具身智能与边缘推理芯片调研：地瓜机器人（S600 / S100）、华为昇腾（310P / 310B / MDC）、黑芝麻智能（华山 A2000 + 武当 C1200）等硬件规格、工具链与端侧适配评估。

## 站内关联阅读

- [π₀ 的 KV cache 到底缓存了什么？从 LLM 自回归到动作流匹配]({{< relref "/posts/pi0-kv-cache/index.md" >}})（算法层推理机制）
- [大模型显存优化与低内存部署]({{< relref "/posts/model-memory-engineering/_index.md" >}})（受限内存加载与端侧显存工程）
- [机器人真机部署踩坑]({{< relref "/posts/机器人真机部署踩坑/_index.md" >}})（真机工程排查系列）
