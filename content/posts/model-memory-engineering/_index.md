---
title: "大模型显存优化与低内存部署"
description: "记录 PyTorch 大模型与 VLA 在受限内存/显存下的零拷贝加载、权重共享、统一内存机制、显存账本与端侧部署实战。"
---

本专栏聚焦**大模型（LLM / VLM / VLA）在受限显存与端侧统一内存环境下的工程落地**：不只停留在“调 API 跑通”，而是把加载峰值、权重共享、缓冲恢复、统一内存与 Swap 机制、推理显存账本拆开讲透，并结合真实部署踩坑过程做复盘。

## 专栏目录与规划

- [第一篇｜在 10 GB 可用内存里塞进 7 GB VLA 模型：PyTorch Meta 初始化、零拷贝流式加载与权重共享实战]({{< relref "/posts/model-memory-engineering/01-zero-copy-meta-loading/index.md" >}})：从 16 GB 统一内存端侧平台加载 `OpenPi π₀.₅` 直接 OOM 的真实案例出发，系统拆解 `torch.device("meta")`、`safetensors` 流式加载、`assign=True` 原位挂接、非持久化 Buffer 恢复、词表权重绑定以及 Linux OOM Killer 兜底策略。
- 第二篇（规划中）｜推理期显存账本：权重之外，KV Cache、前向激活值与显存碎片到底吃掉了多少空间？
- 第三篇（规划中）｜嵌入式统一内存与 `zram` 机制：在 Jetson 等端侧 Linux 平台上正确读懂 `free -h`、带宽竞争与尾延迟抖动。
- 第四篇（规划中）｜量化不只是提速：FP16 / BF16 / FP8 / INT8 / NVFP4 的显存压缩、反量化开销与校准集漂移避坑。

## 站内关联阅读

- [端侧算力芯片与推理加速（专题目录）]({{< relref "/posts/edge-inference/_index.md" >}})（硬件基础、量化编译原理与 OpenPi 端侧实战专栏）
- [VLA 端侧量化实战与 OpenPi 编译踩坑：从 Jetson 环境、校准漂移到脚本精读]({{< relref "/posts/edge-inference/03-openpi-thor-quantization-practice/index.md" >}})
- [π₀ 的 KV cache 到底缓存了什么？从 LLM 自回归到动作流匹配]({{< relref "/posts/pi0-kv-cache/index.md" >}})
- [机器人真机部署踩坑]({{< relref "/posts/机器人真机部署踩坑/_index.md" >}})
