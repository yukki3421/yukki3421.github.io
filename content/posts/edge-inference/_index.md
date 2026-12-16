---
title: "端侧算力芯片与推理加速"
description: "面向具身智能与 VLA 模型的端侧推理芯片选型、硬件基础概念、量化加速与部署调研笔记。"
intro: "本专题记录具身智能与机器人端侧推理相关的硬件基础、量化编译链路、芯片调研与部署加速笔记。内容均整理自公开芯片规格、官方文档、开源工具链以及脱敏后的通用工程方法论。"
planned:
  - "NVIDIA 端侧推理平台调研：Jetson AGX Thor（T5000 / T4000）、Jetson AGX Orin、DGX Spark（GB10）与独显工控机方案横向对比，梳理 JetPack / L4T / TensorRT 软件栈。"
  - "国产具身智能与边缘推理芯片调研：地瓜机器人（S600 / S100）、华为昇腾（310P / 310B / MDC）、黑芝麻智能（华山 A2000 + 武当 C1200）等硬件规格、工具链与端侧适配评估。"
---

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
