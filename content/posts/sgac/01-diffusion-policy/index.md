---
title: "SGAC 笔记（一）｜读懂 Diffusion Policy"
date: 2026-12-04
draft: false
description: "用 Push-T 理解 Diffusion Policy 的训练、U-Net 与 DDIM 十步推理，再对照 π₀ 的 Flow Matching 如何生成连续动作。"
tags: ["SGAC", "Diffusion Policy", "机器人学习", "动作分块"]
math: true
---

**阅读论文**　*Improving Generative Behavior Cloning via Self-Guidance and Adaptive Chunking*（Junhyuk So 等，NeurIPS 2025）。[论文主页](https://proceedings.nips.cc/paper_files/paper/2025/hash/79ce24f9e8d3c4ff5919240eac78a782-Abstract-Conference.html)

想象在 **Push-T** 里，圆形推杆刚把 T 形积木推向目标轮廓，积木忽然滑了一下。机器人要根据新位置纠偏，但如果它每次看到画面就把整份计划换掉，又可能在两条可行路线之间反复切换。SGAC 研究的就是这个执行问题。读它之前，先弄清原版 **Diffusion Policy（DP）** 怎样生成一份动作计划，以及计划生成后是怎么执行的。[Diffusion Policy §2.3](https://arxiv.org/html/2303.04137#S2.SS3) · [SGAC §1](https://arxiv.org/html/2510.12392v1#S1)

<!--more-->

## 1. 策略学的是给定观测的动作块

**Diffusion Policy（DP）学习的是：给定机器人最近看到的情况，接下来一段动作的条件分布。** 设 \(o_t\) 是控制时刻 \(t\) 的观测，比如相机图像和关节状态。最近 \(L\) 步观测记为 \(O_t=(o_{t-L+1},\ldots,o_t)\)，未来 \(H\) 步动作记为 \(A_t=(a_t,\ldots,a_{t+H-1})\)。DP 用人类示范学习这个分布，并在部署时从中采样。[Diffusion Policy §2.3](https://arxiv.org/html/2303.04137#S2.SS3)

$$
A_t \sim p_\theta(\,\cdot\mid O_t).
$$

推杆可以从积木左侧或右侧绕过去，两条路线都可能成功。直接回归一条轨迹可能把它们平均到中间，错过合适的接触点。DP 把整段示范动作当成一个样本，生成时可以从不同路线中采样。原版 DP 的 **Push-T 低维配置**用 9 个积木关键点和推杆位置表示一帧观测，每帧 20 维。这个配置选了 \(L=2\)、\(H=16\)。一步动作 \(a_t=(x,y)\) 表示推杆的二维目标位置，所以 16 步预测组成 **16 × 2 的动作块**。[多模态动作分布 §4.1](https://arxiv.org/html/2303.04137#S4.SS1) · [原版 DP 的 Push-T 观测维度](https://github.com/real-stanford/diffusion_policy/blob/main/diffusion_policy/config/task/pusht_lowdim.yaml#L1) · [观测与动作时域配置](https://github.com/real-stanford/diffusion_policy/blob/main/diffusion_policy/config/train_diffusion_unet_lowdim_workspace.yaml#L14)

| 记号 | 在数什么 | Push-T 示例 |
| --- | --- | --- |
| \(t\) | 机器人执行到哪个控制时刻 | 执行一步后，环境给出新观测 |
| \(k\) | 生成同一个动作块时的扩散步 | 一次去噪计算只更新动作块 |
| \(L\) | 一次规划读入几步观测 | 最近 2 步 |
| \(H\) | 一个动作块包含多少个预测位置 | 预测长度 16 |
| \(h\) | 这一轮真正执行几步 | 可以先执行 8 步，再重新规划 |

扩散等级 \(k\) 在生成计划的计算中变化，机器人在生成完成后才按控制时刻 \(t\) 执行动作。[SGAC 附录 A](https://arxiv.org/html/2510.12392v1#A1)

{{< figure src="./dp-training-inference.png" link="./dp-training-inference.png" class="paper-figure-light" alt="Diffusion Policy 训练从示范动作加已知噪声开始，U-Net 的预测与已知噪声比较并更新权重。推理从随机噪声块开始，固定观测窗口，轮流由 U-Net 预测噪声、DDIM 更新样本，最后输出动作块。" >}}

*图 1。训练循环更新 U-Net 的权重。一次推理固定观测窗口，用训练好的 U-Net 和 DDIM 循环更新当前动作块。*

## 2. 训练时怎样用示范教会模型预测噪声

从示范数据取出一对 \((O_t,A_t^{(0)})\)，其中 \(A_t^{(0)}\) 是干净的示范动作块。随机选一个扩散步 \(k\)，取与动作块同形状的高斯噪声 \(\epsilon\sim\mathcal N(0,I)\)，构造带噪动作块。[DDPM 原论文](https://arxiv.org/abs/2006.11239) · [DP 训练公式](https://arxiv.org/html/2303.04137#S2.SS2)

$$
A_t^{(k)}
=\sqrt{\bar\alpha_k}\,A_t^{(0)}
+\sqrt{1-\bar\alpha_k}\,\epsilon.
$$

\(\bar\alpha_k\) 由预设的噪声日程决定。本文把干净端记为 \(k=0\)，令 \(\bar\alpha_0=1\)，对 \(k\ge1\) 有 \(\bar\alpha_k=\prod_{i=1}^{k}(1-\beta_i)\)。随着 \(k\) 增大，\(\bar\alpha_k\) 减小，带噪动作块里保留的示范信号就更少。U-Net 接收的是整数 \(k\)，调度器用 \(k\) 查到加噪系数。[DDPM 原论文 §2](https://arxiv.org/pdf/2006.11239)

用两个数模拟推杆未来两步的横坐标。假设干净示范是 \(A_t^{(0)}=[0.20,0.60]\)，程序抽出的噪声是 \(\epsilon=[0.50,-0.50]\)。用一组便于手算的混合系数 `0.6` 和 `0.8`，得到

$$
A_t^{(k)}=0.6[0.20,0.60]+0.8[0.50,-0.50]=[0.52,-0.04].
$$

训练程序保留抽到的 \(\epsilon\) 作为答案。网络根据 \(A_t^{(k)}\)、\(k\) 和 \(O_t\) 预测噪声，用预测与答案之间的平方误差更新权重。

$$
\mathcal L(\theta)
=\mathbb E\!\left[
\left\|\epsilon-\epsilon_\theta(A_t^{(k)},k,O_t)\right\|_2^2
\right].
$$

如果网络输出 \([0.40,-0.30]\)，与答案 \([0.50,-0.50]\) 按元素计算的均方误差就是 \((0.10^2+0.20^2)/2=0.025\)。每个训练样本随机选一档噪声，再用加噪公式直接构造 \(A_t^{(k)}\)，模型只需做一次噪声预测就能计算该样本的损失。[采样噪声、加噪与计算损失的源码](https://github.com/junhyukso/SGAC/blob/b885b0acfca214c30a65e1ae24323d3b98c82e76/dp/diffusion_policy/policy/diffusion_unet_lowdim_policy.py#L273)

同一个带噪值 `0.52`，也可以由 \(0.6\times0.60+0.8\times0.20\) 得到。观测在这里提供额外线索。同样的带噪动作，在推杆位于积木左边或右边时，合理的干净动作可能不同。网络从许多这样的示范中，学会结合观测、噪声等级和相邻动作估计噪声。[DP 观测条件](https://arxiv.org/html/2303.04137#S2.SS3)

## 3. U-Net 输入什么，输出什么

**U-Net 的工作是估计当前带噪动作块里的噪声。** 一次前向计算是 \(\hat\epsilon=\epsilon_\theta(A_t^{(k)},k,O_t)\)。DP 原论文给出了条件一维 U-Net 和时序 Transformer 两种实现。[DP §3.1](https://arxiv.org/html/2303.04137#S3.SS1)

**一次 U-Net 预测可以一起看最近 \(L\) 帧。** 这 \(L\) 帧包括当前的最新帧 \(o_t\) 和它前面的 \(L-1\) 帧，合起来就是一次预测用的观测条件 \(O_t\)。原论文把窗口长度记作 \(T_o\)，这里沿用 \(L\)。假设机器人在第 10 个控制时刻开始规划：

- **两帧窗口 \(L=2\)**：把第 9、10 帧 \((o_9,o_{10})\) 一起送给 U-Net。原版 DP 的 Push-T 低维配置就是这样取观测的。[原版 DP 的 Push-T 配置](https://github.com/real-stanford/diffusion_policy/blob/main/diffusion_policy/config/train_diffusion_unet_lowdim_workspace.yaml#L14)
- **三帧窗口 \(L=3\)**：用三帧配置训练的模型会把第 8、9、10 帧 \((o_8,o_9,o_{10})\) 一起作为条件。部署时按训练配置准备 \(L\) 帧，因为它决定了观测条件的输入形状。[DP §2.3](https://arxiv.org/html/2303.04137#S2.SS3)

如果这次规划要做十轮去噪，十轮都用同一份 \(O_{10}\)，逐轮更新的是带噪动作块和扩散步。机器人执行完本轮选定的动作，再根据新的控制时刻取最新的 \(L\) 帧。下表使用 Push-T 的两帧配置，\(B\) 是批次大小。[SGAC 去噪循环](https://github.com/junhyukso/SGAC/blob/b885b0acfca214c30a65e1ae24323d3b98c82e76/dp/diffusion_policy/policy/diffusion_unet_lowdim_policy.py#L107)

| 输入或输出 | Push-T 形状 | 含义 |
| --- | --- | --- |
| 输入 \(A_t^{(k)}\) | `[B,16,2]` | 整个带噪动作块，模型沿动作的时间轴做一维卷积。 |
| 输入 \(k\) | `[B]`，推理时可由一个整数广播 | 指定当前的扩散等级，编码后得到 `[B,256]`。 |
| 输入 \(O_t\) | `[B,2,20]` | 一般是 `[B,L,每帧维度]`。这里两帧各 20 维，归一化后一起展开为 `[B,40]`。 |
| 输出 \(\hat\epsilon\) | `[B,16,2]` | 每个动作时刻、每个坐标对应的噪声估计。 |

动作支路先把 `[B,16,2]` 转成 `[B,2,16]`，第一层卷积输出 `[B,256,16]`。条件支路把 \(k\) 的编码与展平的 \(O_t\) 拼成 `[B,296]`。二者通过 **FiLM** 汇合。以第一个残差块为例，条件支路为 256 个特征通道各生成一对缩放和偏移系数，分别是两个 `[B,256,1]` 张量。对第 \(c\) 个通道的每个时间位置 \(\ell\)，计算 \(z'_{c,\ell}=\gamma_c z_{c,\ell}+\delta_c\)。卷积特征的形状仍是 `[B,256,16]`，它的值已经受观测和 \(k\) 调节。U-Net 继续沿时间轴下采样和上采样，最后输出噪声预测 \(\hat\epsilon\)。[条件残差块与前向计算源码](https://github.com/junhyukso/SGAC/blob/b885b0acfca214c30a65e1ae24323d3b98c82e76/dp/diffusion_policy/model/diffusion/conditional_unet1d.py#L46)

### 两帧观测和两次噪声预测分别在数什么

**两帧是一次预测用的窗口长度，两次是自引导使用的噪声预测数。** 在这个例子里，单次 U-Net 输入始终是一个两帧窗口。原版 DP 每轮去噪只用当前窗口 \(O_t\)。SGAC 的自引导再把窗口向前错开一帧，保持 \(A_t^{(k)}\) 和 \(k\) 相同，用两份窗口分别预测噪声，再合成一次 DDIM 更新所需的预测。[SGAC 式（10）](https://arxiv.org/html/2510.12392v1#S3.SS1) · [Push-T 观测切片](https://github.com/junhyukso/SGAC/blob/b885b0acfca214c30a65e1ae24323d3b98c82e76/dp/diffusion_policy/env_runner/pusht_keypoints_runner.py#L228)

| 一轮去噪 | 当前窗口 \(O_t=(o_{t-1},o_t)\) | 过去窗口 \(O_{t-1}=(o_{t-2},o_{t-1})\) |
| --- | --- | --- |
| 原版 DP | 做一次噪声预测 | — |
| SGAC 的自引导 | 做当前条件下的预测 | 做过去条件下的预测 |

## 4. DDIM 怎样用噪声预测更新动作块

**DDIM（Denoising Diffusion Implicit Models）是扩散模型的采样方法。** U-Net 给出噪声预测，DDIM 用调度器预设的系数更新动作块。每次更新的输入是当前样本 \(A_t^{(k)}\)、预测噪声 \(\hat\epsilon\) 和档位 \(k,j\)。两个张量的形状都是 `[B,16,2]`，档位决定公式使用哪两个累计系数。[DDIM 原论文](https://arxiv.org/abs/2010.02502)

确定性 DDIM 先反解加噪公式，得到本轮的干净动作估计 \(\widehat A_t^{(0)}\)，再用较低噪声档位 \(j<k\) 的系数，构造下一轮的输入 \(A_t^{(j)}\)。两者都保持 `[B,16,2]` 的形状。

$$
\widehat A_t^{(0)}
=\frac{A_t^{(k)}-\sqrt{1-\bar\alpha_k}\,\hat\epsilon}
       {\sqrt{\bar\alpha_k}}.
$$

$$
A_t^{(j)}
=\sqrt{\bar\alpha_j}\,\widehat A_t^{(0)}
+\sqrt{1-\bar\alpha_j}\,\hat\epsilon.
$$

沿用训练小例子里的数字来手算一次更新。假设 U-Net 恰好猜中噪声，反推得到 \(\widehat A_t^{(0)}=[0.20,0.60]\)。如果下一档的两项系数取 `0.8` 和 `0.6`，更新得到 \(A_t^{(j)}=[0.46,0.18]\)。**`[0.20, 0.60]` 是本轮的干净动作估计，`[0.46, 0.18]` 才是下一轮 U-Net 收到的样本。** 代码里的两个输出分别叫 `pred_original_sample` 和 `prev_sample`，采样循环用后者继续更新。[DDIM 调度器源码](https://github.com/huggingface/diffusers/blob/v0.18.2/src/diffusers/schedulers/scheduling_ddim.py#L398) · [SGAC 采样循环](https://github.com/junhyukso/SGAC/blob/b885b0acfca214c30a65e1ae24323d3b98c82e76/dp/diffusion_policy/policy/diffusion_unet_lowdim_policy.py#L107)

为什么已经能算出 \(\widehat A_t^{(0)}\)，还要多轮更新？起始噪声较高时，反推公式的分母 \(\sqrt{\bar\alpha_k}\) 很小。如果它等于 `0.1`，减去估计噪声后残留的 `0.01` 会被放大成 `0.10` 的动作误差。逐步降低噪声后，U-Net 可以根据更新后的样本重新估计。到最后一跳 \(j=0\)，\(\bar\alpha_0=1\)，式子中的噪声项变为零，得到最终的动作块 \(A_t^{(0)}\)。

### 十步去噪的循环

一次规划开始时，固定最新观测 \(O_t\)，用 `torch.randn` 抽一份纯噪声 \(A_t^{(K)}\sim\mathcal N(0,I)\)。为数清十次更新，假设从 \(K=100\) 出发，每次把档位减 10。示意档位如下，箭头表示一次更新。

```text
100 → 90 → 80 → 70 → 60 → 50 → 40 → 30 → 20 → 10 → 0
```

第一轮在 \(k=100\) 预测噪声，更新到 \(j=90\)。第二轮把刚得到的 \(A_t^{(90)}\) 喂给同一个 U-Net，重新预测噪声并更新到 \(80\)。第十轮从 \(10\) 更新到 \(0\)。伪代码里，`O_t` 是归一化观测，`alpha_bar` 是调度器的累计系数表，`sample` 始终是一整个 `[B,16,2]` 的动作块。

```python
levels = [100, 90, 80, 70, 60, 50, 40, 30, 20, 10, 0]
B = O_t.shape[0]
obs_cond = O_t.reshape(B, 40)
sample = torch.randn(B, 16, 2, device=O_t.device, dtype=O_t.dtype)

for k, j in zip(levels[:-1], levels[1:]):
    eps_hat = unet(sample, k, global_cond=obs_cond)
    clean = (sample - (1 - alpha_bar[k]).sqrt() * eps_hat) / alpha_bar[k].sqrt()
    sample = alpha_bar[j].sqrt() * clean + (1 - alpha_bar[j]).sqrt() * eps_hat

action_chunk = sample  # A_t^(0)
```

真实代码可以用 `scheduler.set_timesteps(10)` 生成十步采样的档位，再用 `scheduler.step(eps_hat, k, sample).prev_sample` 取本轮更新的结果。仓库还启用了对干净动作估计的裁剪。**原版 DP 的十步去噪包含十次 U-Net 噪声预测和十次 DDIM 更新**，观测 \(O_t\) 在这十轮里固定。每次规划重新抽取初始噪声，使得同一个观测可以对应不同的动作路线。SGAC 主文仿真采用 30 次 DDIM 更新。[DDIM 更新源码](https://github.com/huggingface/diffusers/blob/v0.18.2/src/diffusers/schedulers/scheduling_ddim.py#L398) · [SGAC 评估配置](https://github.com/junhyukso/SGAC/blob/b885b0acfca214c30a65e1ae24323d3b98c82e76/dp/eval_isa.py#L99)

## 5. 动作块执行几步，为什么重要

原版 DP 用的是滚动时域控制。每次预测 \(H\) 步，先执行前 \(h\le H\) 步，再用新观测 \(O_{t+h}\) 生成下一份动作计划。比如预测 16 步、执行 8 步时，每执行 8 步就更新一次计划。**去噪步数决定生成一份计划要迭代多少次，\(h\) 决定机器人多久重新规划一次。**[DP §2.3](https://arxiv.org/html/2303.04137#S2.SS3)

```text
最新观测 → 生成一个动作块 → 执行其中 h 步 → 读取新观测
             ↑                                  │
             └────────── 开始下一轮规划 ──────────┘
```

这个 \(h\) 带来了开篇的取舍。连续执行多步可以沿着同一条轨迹走，但如果积木刚开始就滑了，策略要等到下一次规划才能根据新位置调整。把 \(h\) 降到 1 可以更频繁地用到新观测，但每次都重新从随机噪声采样，可能上一轮准备从左侧绕、下一轮又要往右走。两份计划单独看都合理，只执行各自的一小截，接起来就可能来回摆动。[SGAC §2.3](https://arxiv.org/html/2510.12392v1#S2.SS3) · [BID 原论文](https://arxiv.org/abs/2408.17355)

这对应了 SGAC 的两个改动位置。**自引导（SG）修改交给 DDIM 的噪声预测 \(\hat\epsilon\)，从而改变采出的动作块。自适应分块（AC）比较新旧计划在同一执行时刻的动作，再决定是否替换正在执行的计划。** 下一篇沿这两个位置拆解公式和实验。[SGAC §3](https://arxiv.org/html/2510.12392v1#S3)

## 6. Diffusion Policy 和 Flow Matching 的区别与联系

**Diffusion Policy 是一套生成并执行动作块的机器人策略。Flow Matching 是一种训练生成模型的方法，\(\pi_0\) 用它来生成动作块。** 放到同一层来比较，原版 DP 和 \(\pi_0\) 都根据条件生成连续动作块，也都可以从高斯噪声出发逐步更新。最直接的区别在于**网络预测什么，以及采样器拿这个预测怎样更新**。[DP §2.3](https://arxiv.org/html/2303.04137#S2.SS3) · [π₀ §IV](https://arxiv.org/html/2410.24164#S4)

{{< figure src="./dp-flow-matching.png" link="./dp-flow-matching.png" class="paper-figure-light" alt="从纯高斯噪声生成动作块的两条推理路线。原版 Diffusion Policy 预测噪声，再按下一档噪声系数做 DDIM 更新。以 π₀ 为例的 Flow Matching 预测速度，再沿速度做 Euler 更新。两条路线都重复更新至输出动作块。" >}}

*图 2。两条路线每轮都更新一整个动作块。图中 DP 采用本文演示的 DDIM 采样，Flow Matching 采用 π₀ 的 Euler 积分。*

### π₀ 的训练目标和损失

**π₀ 用均方误差训练网络预测速度，监督标签是干净示范动作减去随机噪声。** 取一条示范 \((O_t,A_t^{(0)})\)，这里把图像、语言指令和机器人状态合称为 \(O_t\)。再抽一份与示范动作同形状的高斯噪声 \(\epsilon\)，随机选一个生成时间 \(u\in[0,1]\)。按论文的时间方向，\(u=0\) 是噪声端，\(u=1\) 是动作端。[π₀ §IV](https://arxiv.org/html/2410.24164#S4)

用这两个端点做线性插值，得到网络的输入 \(\widetilde A_t(u)\)。对这条直线求导，得到训练程序手里的**目标速度** \(v^\star\)。

$$
\widetilde A_t(u)=(1-u)\epsilon+uA_t^{(0)},\qquad
v^\star=\frac{d\widetilde A_t(u)}{du}=A_t^{(0)}-\epsilon.
$$

动作专家根据 \(\widetilde A_t(u)\)、\(u\) 和 \(O_t\) 预测 \(\hat v\)。目标和预测的形状都与动作块相同。设动作块有 \(H\) 步，每步 \(D_a\) 个坐标，把每个元素的速度误差平方后取平均，就是条件流匹配损失。公式里的期望对示范、噪声和随机选到的生成时间取平均。[π₀ 条件流匹配损失](https://arxiv.org/html/2410.24164#S4) · [OpenPI `compute_loss`](https://github.com/Physical-Intelligence/openpi/blob/main/src/openpi/models/pi0.py#L189)

$$
\hat v=v_\theta(\widetilde A_t(u),u,O_t),\qquad
\mathcal L_{\mathrm{FM}}(\theta)
=\mathbb E\!\left[\frac{1}{H D_a}\left\|\hat v-v^\star\right\|_2^2\right].
$$

用第 2 节的两个数来手算一次。示范还是 \(A_t^{(0)}=[0.20,0.60]\)，噪声还是 \(\epsilon=[0.50,-0.50]\)。假设抽到 \(u=0.5\)：

- **网络收到的中间动作块**是 \(\widetilde A_t(0.5)=[0.35,0.05]\)，另外输入 \(u=0.5\) 和观测 \(O_t\)。
- **训练标签**是 \(v^\star=[0.20,0.60]-[0.50,-0.50]=[-0.30,1.10]\)。同一对示范和噪声在这条直线上的速度恒定，改变 \(u\) 会改变喂给网络的中间动作块。
- **如果网络预测** \(\hat v=[-0.20,0.90]\)，损失就是 \((0.10^2+(-0.20)^2)/2=0.025\)。优化器用这个误差更新权重。

同一组示范和噪声，原版 DP 的训练答案是噪声 \([0.50,-0.50]\)，π₀ 的训练答案是速度 \([-0.30,1.10]\)。两者都用平方误差，每个训练样本都可以随机选一个档位或时间点，直接构造一次前向所需的输入。[DP 训练公式](https://arxiv.org/html/2303.04137#S2.SS2) · [π₀ §IV](https://arxiv.org/html/2410.24164#S4)

### 推理时沿预测的速度更新动作块

开始规划时固定 \(O_t\)，从 \(\widetilde A_t(0)\sim\mathcal N(0,I)\) 出发。每轮让动作专家根据**当前样本**重新预测速度 \(\hat v\)，再用 Euler 法沿该方向更新整个动作块。这里的速度描述**动作块如何随生成时间 \(u\) 变化**。[π₀ §IV](https://arxiv.org/html/2410.24164#S4)

$$
\widetilde A_t(u+\Delta u)
\approx\widetilde A_t(u)+\Delta u\,\hat v.
$$

假设推理走到 \(u=0.5\) 时，样本恰好是 \([0.35,0.05]\)，预测速度是 \([-0.20,0.90]\)。用 \(\Delta u=0.1\) 就更新为 \([0.35,0.05]+0.1[-0.20,0.90]=[0.33,0.14]\)，这个结果交给 \(u=0.6\) 的下一轮。按这个步长，从纯噪声到动作端一共更新十次。第 4 节的十步 DDIM 同样更新十次，每轮用预测噪声反推干净动作，再构造下一档样本。两套循环里，机器人的控制时刻 \(t\) 都固定在当前这次规划。[DDIM 原论文](https://arxiv.org/abs/2010.02502) · [π₀ 采样设置](https://arxiv.org/html/2410.24164#S4)

读 OpenPI 代码时，把其中的 `time` 看成 \(1-u\)。这个约定下，噪声位于 `time=1`，速度标签写成 `noise - actions`，Euler 步长也取负数，采样沿 `time=1` 走到 `0`。换回论文的时间方向，就得到这里的 \(A_t^{(0)}-\epsilon\) 和正步长。[OpenPI 训练与采样源码](https://github.com/Physical-Intelligence/openpi/blob/main/src/openpi/models/pi0.py#L195)

### 同一条路径上，两种预测可以换算

在线性插值的例子里，\(\widetilde A_t(u)=\epsilon+u(A_t^{(0)}-\epsilon)\)。如果已经知道中间样本，速度和噪声就有下面的关系：

$$
A_t^{(0)}-\epsilon=\frac{\widetilde A_t(u)-\epsilon}{u},\qquad 0<u<1.
$$

所以，**在这条线性路径上**训练出的噪声预测 \(\hat\epsilon\)，可以代入右边换成速度预测。Flow Matching 可以选择线性路径，也可以使用扩散的概率路径。本文对照的原版 DP 和 \(\pi_0\) 各自采用了不同的路径和训练目标。读到 SGAC 把方法扩展到 \(\pi_0\) 时，可以先认出两层接口：生成端对当前和过去的条件做引导，执行端处理的是已经生成的动作块。[Flow Matching 原论文 §4](https://arxiv.org/html/2210.02747#S4) · [SGAC §5](https://arxiv.org/html/2510.12392v1#S5) · [站内 π₀ 流匹配笔记]({{< relref "/posts/pi0-kv-cache/index.md" >}})
