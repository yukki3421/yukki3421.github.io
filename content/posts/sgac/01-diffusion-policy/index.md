---
title: "SGAC 笔记（一）｜读懂 Diffusion Policy"
date: 2026-12-04
draft: false
description: "用 Push-T 理解 Diffusion Policy：如何从示范学习噪声预测，如何用 DDIM 从随机数生成动作，以及为什么动作块需要重规划。"
tags: ["SGAC", "Diffusion Policy", "机器人学习", "动作分块"]
math: true
---

**阅读论文**　*Improving Generative Behavior Cloning via Self-Guidance and Adaptive Chunking*（Junhyuk So 等，NeurIPS 2025）。[论文主页](https://proceedings.nips.cc/paper_files/paper/2025/hash/79ce24f9e8d3c4ff5919240eac78a782-Abstract-Conference.html)

想象在 **Push-T** 里，圆形推杆刚把 T 形积木推向目标轮廓，积木忽然滑了一下。机器人要根据新位置纠偏，但如果它每次看到画面就把整份计划换掉，又可能在两条可行路线之间反复切换。SGAC 研究的就是这个执行问题。读它之前，先弄清原版 **Diffusion Policy（DP）** 怎样生成一份动作计划，以及计划生成后是怎么执行的。[Diffusion Policy §2.3](https://arxiv.org/html/2303.04137#S2.SS3) · [SGAC §1](https://arxiv.org/html/2510.12392v1#S1)

<!--more-->

## 1. 策略学的是给定观测的动作块

**行为克隆（Behavior Cloning）**从示范学习控制策略。数据是一段段记录好的观测和动作。比如在 Push-T 里，一步动作是推杆的二维目标位置 \((x,y)\)。以 SGAC 仓库的低维配置为例，一帧观测用 T 形积木的 9 个二维关键点和推杆的二维位置表示，共 20 维。取最近两帧得到观测窗口 \(O_t\)，策略用它来生成一段动作 \(A\)。[DP 项目页](https://diffusion-policy.cs.columbia.edu/) · [Push-T 低维观测配置](https://github.com/junhyukso/SGAC/blob/b885b0acfca214c30a65e1ae24323d3b98c82e76/dp/diffusion_policy/config/task/pusht_lowdim.yaml#L1)

同一个场景可能有几条可行的推法，比如从积木左侧绕过去，或者从右侧绕过去。直接用均方误差回归一条轨迹，可能把两种走法平均成一条走向中间的路线，错过能让积木转向的接触点。DP 把示范里的整段动作当作一个样本，学习条件分布 \(p(A\mid O_t)\)。推理时从这个分布采一段动作。以 16 步、每步两个坐标为例，模型一次生成的是一个 **16 × 2 的矩阵**。[Diffusion Policy §2.3](https://arxiv.org/html/2303.04137#S2.SS3) · [多模态动作分布 §4.1](https://arxiv.org/html/2303.04137#S4.SS1)

| 记号 | 在数什么 | Push-T 示例 |
| --- | --- | --- |
| \(t\) | 机器人执行到哪个控制时刻 | 执行一步后，环境给出新观测 |
| \(k\) | 当前动作块处在哪一档扩散噪声等级 | 调度器把选定的等级交给 U-Net |
| \(H\) | 一个动作块包含多少个预测位置 | 预测长度 16 |
| \(h\) | 这一轮真正执行几步 | 可以先执行 8 步，再重新规划 |

扩散等级 \(k\) 在生成计划的计算中变化，机器人在生成完成后才按控制时刻 \(t\) 执行动作。[SGAC 附录 A](https://arxiv.org/html/2510.12392v1#A1)

## 2. 训练时怎样用示范教会模型预测噪声

从数据集取一对观测和干净动作块 \((O_t,A)\)。随机抽一个扩散等级 \(k\)，再抽一个与动作块同形状的标准高斯噪声 \(Z\)。调度器按预设日程计算累计系数 \(\bar\alpha_k=\prod_{i=0}^{k}(1-\beta_i)\)，用它混合动作和噪声。下面把动作系数记成 \(a_k\)，噪声系数记成 \(b_k\)。[DDPM 原论文](https://arxiv.org/abs/2006.11239) · [DP 训练公式](https://arxiv.org/html/2303.04137#S2.SS2)

$$
a_k=\sqrt{\bar\alpha_k},\qquad b_k=\sqrt{1-\bar\alpha_k},\qquad
X_k=a_k A+b_k Z.
$$

用两个数模拟推杆未来两步的横坐标。假设干净示范是 \(A=[0.20,0.60]\)，程序抽出的噪声是 \(Z=[0.50,-0.50]\)。取一组便于手算的系数 \(a_k=0.6\)、\(b_k=0.8\)，混合后得到：

$$
X_k=0.6[0.20,0.60]+0.8[0.50,-0.50]=[0.52,-0.04].
$$

**U-Net 收到的是 \(X_k\)、整数 \(k\) 和观测 \(O_t\)**。训练程序保留抽到的 \(Z\) 作监督。如果网络输出 \([0.40,-0.30]\)，就拿它与 \([0.50,-0.50]\) 比较。均方误差是 \((0.10^2+0.20^2)/2=0.025\)，优化器用它更新权重。每个训练样本随机选一档噪声直接构造，训练过程由许多这样的独立样本组成。[采样噪声、加噪与计算损失的源码](https://github.com/junhyukso/SGAC/blob/b885b0acfca214c30a65e1ae24323d3b98c82e76/dp/diffusion_policy/policy/diffusion_unet_lowdim_policy.py#L273)

同一个带噪值 `0.52`，也可以由 \(0.6\times0.60+0.8\times0.20\) 得到。观测在这里提供额外线索。同样的带噪动作，在推杆位于积木左边或右边时，合理的干净动作可能不同。网络从许多这样的示范中，学会结合观测、噪声等级和相邻动作估计噪声。[DP 观测条件](https://arxiv.org/html/2303.04137#S2.SS3)

## 3. U-Net 怎样把观测用进噪声预测

DP 原论文给出了条件一维 U-Net 和时序 Transformer 两种实现。看仓库里的 **Push-T 全局条件 U-Net** 就足够理解下篇。设批次大小为 \(B\)，这里有两条输入支路。[DP §3.1](https://arxiv.org/html/2303.04137#S3.SS1) · [低维 U-Net 配置](https://github.com/junhyukso/SGAC/blob/b885b0acfca214c30a65e1ae24323d3b98c82e76/dp/diffusion_policy/config/train_diffusion_unet_lowdim_workspace.yaml#L14)

| 支路 | 输入 | 怎样处理 |
| --- | --- | --- |
| 动作 | 带噪块 `[B,16,2]` | 转成 `[B,2,16]`。一维卷积沿 16 个时间位置滑动，同时读取 \(x,y\) 通道，第一层输出 `[B,256,16]`。 |
| 条件 | 两帧观测 `[B,2,20]` 与扩散步 \(k\) | 观测展开成 `[B,40]`，\(k\) 编码成 `[B,256]`，拼成 `[B,296]` 的条件向量。 |

两条支路在条件残差块的 **FiLM** 运算汇合。以第一个残差块为例，条件向量经过全连接层，为 256 个卷积特征通道各生成一对缩放、偏移系数。对第 \(c\) 个通道，每个时间位置 \(\ell\) 都做 \(z'_{c,\ell}=\gamma_c z_{c,\ell}+\delta_c\)。这一层可以随观测变化调整特征，输入输出的形状都仍是 `[B,256,16]`。随后 U-Net 把时间轴经过 \(16\to8\to4\to8\to16\) 的下采样和上采样，使用跳跃连接保留局部信息，最后输出 `[B,16,2]` 的噪声预测 \(\hat Z\)。[条件残差块与前向计算源码](https://github.com/junhyukso/SGAC/blob/b885b0acfca214c30a65e1ae24323d3b98c82e76/dp/diffusion_policy/model/diffusion/conditional_unet1d.py#L46)

## 4. 推理时 DDIM 如何把随机数变成动作

一次规划开始时，先读最新观测窗口 \(O_t\)，再用 `torch.randn` 抽一份与动作块同形状的随机数。一次规划中的观测保持固定。去噪循环的每一轮，训练好的 U-Net 根据当前带噪块、当前噪声等级和这份观测预测 \(\hat Z\)，**DDIM 再用这个预测更新动作块**。[DDIM 原论文](https://arxiv.org/abs/2010.02502) · [初始化与去噪循环源码](https://github.com/junhyukso/SGAC/blob/b885b0acfca214c30a65e1ae24323d3b98c82e76/dp/diffusion_policy/policy/diffusion_unet_lowdim_policy.py#L78)

在常用的确定性 DDIM 更新中，先根据加噪公式反推一份干净动作估计，再用较低噪声等级 \(j\) 的系数构造交给下一轮的样本：

$$
\widehat A=\frac{X_k-b_k\hat Z}{a_k},\qquad
X_j=a_j\widehat A+b_j\hat Z.
$$

沿用第 2 节的数字。假设 U-Net 恰好猜中噪声，反推得到 \(\widehat A=[0.20,0.60]\)。用示意的下一档系数 \((a_j,b_j)=(0.8,0.6)\)，就得到 \(X_j=[0.46,0.18]\)。**`[0.20, 0.60]` 是这一次的干净动作估计，`[0.46, 0.18]` 才是下一轮 U-Net 接收的输入。** 后者的噪声系数更小，网络可以根据更新后的样本再估计一次。只在最后一轮把完整动作块交给控制逻辑。[DDIM §4](https://arxiv.org/abs/2010.02502)

为什么当前轮已经能算 \(\widehat A\)，还要继续？在起始的高噪声等级，动作系数 \(a_k\) 小，减去噪声后剩下的误差也要除以这个小数。比如动作在加噪前乘了 `0.1`，残留 `0.01` 的误差就会变成 `0.10` 的动作误差。多轮采样从高噪声逐步走向低噪声，让模型有机会根据中间样本反复修正。SGAC 仿真里的 **DDIM-30 指 30 次更新，每次都更新整个动作矩阵**。[SGAC 仿真设置](https://arxiv.org/html/2510.12392v1#S4.SS1)

## 5. 动作块执行几步，为什么重要

原版 DP 用的是滚动时域控制。比如用最近两帧观测预测 16 步，先执行其中 8 步，接着读取新观测，再生成下一份动作计划。[DP §2.3](https://arxiv.org/html/2303.04137#S2.SS3)

```text
最新观测 → 生成一个动作块 → 执行其中 h 步 → 读取新观测
             ↑                                  │
             └────────── 开始下一轮规划 ──────────┘
```

这个 \(h\) 带来了开篇的取舍。连续执行多步可以沿着同一条轨迹走，但如果积木刚开始就滑了，策略要等到下一次规划才能根据新位置调整。把 \(h\) 降到 1 可以更频繁地用到新观测，但每次都重新从随机噪声采样，可能上一轮准备从左侧绕、下一轮又要往右走。两份计划单独看都合理，只执行各自的一小截，接起来就可能来回摆动。[SGAC §2.3](https://arxiv.org/html/2510.12392v1#S2.SS3) · [BID 原论文](https://arxiv.org/abs/2408.17355)

有了这张流程图，读 SGAC 时只要找两个位置。**自引导（SG）插在 U-Net 预测与 DDIM 更新之间，改变候选动作的生成。自适应分块（AC）插在候选生成与动作下发之间，决定是否替换旧计划。** 下一篇沿这两个位置拆解公式和实验。[SGAC §3](https://arxiv.org/html/2510.12392v1#S3)

论文还把方法扩展到 \(\pi_0\)。它也从高斯噪声生成连续动作块，训练时用 **Flow Matching** 学习噪声到动作的速度场，采样时沿该速度场逐步更新。读到 SGAC 的 VLA 实验时，可以把它对照到上图的「生成一个动作块」这一步。[SGAC §5](https://arxiv.org/html/2510.12392v1#S5) · [站内 π₀ 流匹配笔记]({{< relref "/posts/pi0-kv-cache/index.md" >}})
