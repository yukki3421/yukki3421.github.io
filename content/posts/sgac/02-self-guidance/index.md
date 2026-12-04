---
title: "SGAC 笔记（二）｜自引导如何改进动作采样"
date: 2026-12-04
draft: true
description: "从原版 Diffusion Policy 的采样问题出发，读懂 SGAC 为什么用过去观测做参照，以及一次 DDIM 更新在代码里发生了什么变化。"
tags: ["SGAC", "Diffusion Policy", "机器人学习", "自引导"]
math: true
---

**阅读论文**　*Improving Generative Behavior Cloning via Self-Guidance and Adaptive Chunking*（Junhyuk So 等，NeurIPS 2025）。[论文主页](https://proceedings.nips.cc/paper_files/paper/2025/hash/79ce24f9e8d3c4ff5919240eac78a782-Abstract-Conference.html)

机械臂已经抓起一个物体，正准备把它放进杯子。这时杯子被挪了一点，最新观测已经反映出这个变化。原版 Diffusion Policy 会用新观测生成下一份动作计划。**SGAC 的自引导问的是，既然手头有刚才和现在的观测，能不能利用这两份观测之间的信息，让采样出来的动作更贴合当前情况？** [论文引言与图 1](https://arxiv.org/html/2510.12392v1#S1.F1)

<!--more-->

[第一篇｜读懂 Diffusion Policy]({{< relref "/posts/sgac/01-diffusion-policy/index.md" >}}) 已经把基础流程拆开了。每轮去噪时，U-Net 根据一份带噪动作块预测噪声，DDIM 用预测更新动作块。这篇从这两个模块之间的接口开始。

## 1. 动机｜为什么还要改采样？

**第一，训练好的策略仍会偶尔采到不合适的动作。** Diffusion Policy 学的是给定观测的动作分布。比如在 Push-T 里，从积木左侧或右侧接近都可能是合理方案，某些接触角度却会把积木推得更偏。采样的随机性会让策略偶尔取到这样的方案，而一条动作序列里的早期偏差会影响后续接触。论文图 2 对照了原版 DP 和加自引导后的动作分布。[论文 §2.4 与图 2](https://arxiv.org/html/2510.12392v1#S3.F2)

**第二，最新观测里包含了刚发生的变化。** 例如，杯子往右挪后，当前画面比上一帧更支持朝右伸的动作。如果把两份画面分别交给同一个模型，可以看到它对**同一个带噪动作块**的判断随观测更新改变了多少。作者用这个变化作为引导信号，放大当前条件相对于过去条件带来的影响。[论文 §3.1](https://arxiv.org/html/2510.12392v1#S3.SS1)

## 2. 方法创新｜用过去观测下的预测作参照

传统的扩散引导也会组合两份预测。Classifier-Free Guidance 常用有条件预测和无条件预测的差值。AutoGuidance 则用同一观测下的强模型和弱模型做对照。**SG 的设计是固定同一个训练好的策略，把过去观测下的输出当作参照。** 这样，引导的方向来自模型对一段真实观测变化的响应，接入时直接使用现有权重。[SGAC §2.4 与 §3.1](https://arxiv.org/html/2510.12392v1#S2.SS4) · [AutoGuidance 原论文](https://arxiv.org/abs/2406.02507)

{{< figure src="./paper-figure-1.png" link="./paper-figure-1.png" class="paper-figure-light" alt="SGAC 原文图 1。左侧展示同一带噪动作块在当前和过去观测条件下各做一次噪声预测，然后加权组合。右侧用橙色、蓝色和紫色曲线示意旧观测、当前观测以及自引导得到的动作分布。" >}}

*原文图 1。左边画一次去噪怎么做，右边画动作分布可能怎样改变。* [原图，So 等，CC BY 4.0](https://arxiv.org/html/2510.12392v1#S1.F1)

### 2.1 同一个带噪动作块，换两组观测

沿用第一篇的记号。\(t\) 是机器人控制时刻，\(k\) 是一次规划内部的扩散步。做第 \(k\) 轮去噪时，固定 \(A_t^{(k)}\) 和 \(k\)，让同一个 U-Net 分别在当前窗口 \(O_t\) 和过去窗口 \(O_{t-\Delta t}\) 下预测噪声：[论文式（10）](https://arxiv.org/html/2510.12392v1#S3.SS1)

$$
\begin{aligned}
g_{\mathrm{now}}&=\epsilon_\theta(A_t^{(k)},k,O_t),\\
g_{\mathrm{past}}&=\epsilon_\theta(A_t^{(k)},k,O_{t-\Delta t}),\\
\hat\epsilon_{\mathrm{SG}}&=g_{\mathrm{now}}+w\bigl(g_{\mathrm{now}}-g_{\mathrm{past}}\bigr).
\end{aligned}
$$

两份输出都是噪声预测，形状与动作块相同。**括号里的差值来自观测条件的改变。** 比如同一个坐标，过去观测下预测为 `0.10`，当前观测下预测为 `0.30`。取 \(w=1\)，就沿这次变化再加 `0.20`，把 `0.50` 交给 DDIM。DDIM 更新一次动作块，下一轮再用更新后的样本重复这三行。\(w=0\) 时，公式给出的就是原版 DP 的预测。[论文式（10）](https://arxiv.org/html/2510.12392v1#S3.SS1) · [采样循环源码](https://github.com/junhyukso/SGAC/blob/b885b0acfca214c30a65e1ae24323d3b98c82e76/dp/diffusion_policy/policy/diffusion_unet_lowdim_policy.py#L107)

### 2.2 窗口有几帧，与窗口相隔几步

论文的 Push-T 配置每路用 **两帧观测**，过去窗口整体往前移 **一个控制步**。以机器人在第 10 个控制时刻开始规划为例：[论文附录 A，表 3](https://arxiv.org/html/2510.12392v1#A1.T3) · [观测切片源码](https://github.com/junhyukso/SGAC/blob/b885b0acfca214c30a65e1ae24323d3b98c82e76/dp/diffusion_policy/env_runner/pusht_keypoints_runner.py#L228)

| 条件 | U-Net 一次预测收到的观测 |
| --- | --- |
| 当前窗口 \(O_{10}\) | 第 9、10 帧 |
| 过去窗口 \(O_9\) | 第 8、9 帧 |

**窗口长度 \(L=2\) 决定每路看几帧，\(\Delta t=1\) 决定两路错开几帧。** 一次生成动作块时，这两个窗口都固定。DDIM 循环里反复变化的是带噪动作块和扩散等级。在论文的表述里，两路预测可以放在同一个 batch。开源低维 U-Net 的对应分支会在两路输入有差异时分别调用模型，然后只做一次 `scheduler.step(...)`。[论文 §3.1](https://arxiv.org/html/2510.12392v1#S3.SS1) · [低维 U-Net 实现](https://github.com/junhyukso/SGAC/blob/b885b0acfca214c30a65e1ae24323d3b98c82e76/dp/diffusion_policy/policy/diffusion_unet_lowdim_policy.py#L121)

## 3. 为什么这种组合可能有效？

### 从图 1 读动作分布

图 1 右侧的**橙线**表示旧观测下的动作分布，**蓝线**表示当前观测下原版 DP 的分布，**紫线**表示加自引导后的分布。在 `robot move` 例子里，机械臂动了而杯子还在原处，紫线更集中。在 `cup move` 例子里，杯子也动了，紫线相对于蓝线进一步偏向新杯子一侧。曲线画的是候选动作的分布，峰的位置和宽度分别帮助理解偏向哪些动作、采样有多集中。[论文图 1](https://arxiv.org/html/2510.12392v1#S1.F1)

论文式（11）用一个比例解释这种偏向。把当前与过去观测下的概率密度分别简写成 \(p_{\mathrm{now}}(a)\) 和 \(p_{\mathrm{past}}(a)\)，引导对动作 \(a\) 的相对加权可以写成：[论文式（11）](https://arxiv.org/html/2510.12392v1#S3.SS1)

$$
p_{\mathrm{SG}}(a)\propto p_{\mathrm{now}}(a)
\left(\frac{p_{\mathrm{now}}(a)}{p_{\mathrm{past}}(a)}\right)^w.
$$

比如「朝新杯口伸」这条候选，当前画面下的支持度高，过去画面下的支持度低，比值就大，因而获得更高的相对权重。左图给出的是实际执行的噪声预测组合，右图和这个比例给出的是从动作分布看它的直觉。[论文 §3.1](https://arxiv.org/html/2510.12392v1#S3.SS1)

### 从短时间变化读同一个公式

取 \(w=1\) 时，引导后的预测写成 \(2g_{\mathrm{now}}-g_{\mathrm{past}}\)。如果模型预测在相邻观测间变化得足够平滑，这就是用过去到现在的变化做一次线性外推。它解释了作者为什么选相邻观测作为参照，以及为何称这种引导能够增强短期响应。这个解释依赖局部平滑性，实际算法只用当前和过去就能算出一轮更新。[论文式（12）–（13）](https://arxiv.org/html/2510.12392v1#S3.SS1)

## 4. 图 3 怎样验证自引导强度

{{< figure src="./paper-figure-3.svg" link="./paper-figure-3.svg" class="paper-figure-light" alt="SGAC 原文图 3。横轴为自引导强度 w，纵轴为 Push-T 得分。五条曲线对应扰动强度 P 从 0 到 4。星号标出在给定扰动下得分最高的已测强度。" >}}

*原文图 3。固定一种颜色，就能看到同一档环境扰动下，引导强度怎样影响任务得分。* [原图，So 等，CC BY 4.0](https://arxiv.org/html/2510.12392v1#S3.F3)

横轴 \(w\) 是推理时设定的引导强度。颜色 \(P\) 是 Push-T 环境的额外扰动：每执行一个控制动作，仿真先完成物理更新，再给积木的位置加上 \((P,P)\)，最后返回新观测。\(P=0\) 时没有这一项额外漂移，\(P=1\) 时每个环境步给两个位置坐标各加一个仿真单位。纵轴是 Push-T 的任务得分，越高越好。[论文附录 A 的扰动实现](https://arxiv.org/html/2510.12392v1#A1.SS0.SSS0.Px2) · [Push-T 环境源码](https://github.com/junhyukso/SGAC/blob/b885b0acfca214c30a65e1ae24323d3b98c82e76/dp/diffusion_policy/env/pusht/pusht_env.py#L111)

从紫线 \(P=4\) 读起。随着 \(w\) 增大，得分先上升，约在 \(w=2.7\) 处达到这组候选值中的最高点，随后又降下来。再比较不同颜色的星号，最佳已测设置整体随扰动增大而右移。**这个实验支持按任务和扰动条件试选 \(w\)**。它汇报的是整回合的任务得分，具体是哪一次去噪或哪一步动作带来的变化，要依靠图 1、图 2 的机制示意来理解。[论文图 2、图 3 与附录 A](https://arxiv.org/html/2510.12392v1#S3.F2)
