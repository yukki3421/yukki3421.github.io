---
title: "论文笔记｜LAP 怎样用语言动作实现零样本跨本体迁移"
date: 2026-12-08
draft: false
math: true
description: "从一段末端轨迹推导语言动作标签，再读懂 LAP-3B 的双路监督、流匹配、停止梯度和真机零样本实验。"
tags: ["VLA", "论文笔记", "LAP", "跨本体迁移", "流匹配"]
cover:
  image: "cover.png"
  alt: "LAP 原论文首页标题与作者"
  caption: "封面截自 Zha 等人的 [LAP 原论文首页](https://arxiv.org/pdf/2602.10556v2#page=1)。"
---

机械臂已经夹住一支马克笔，下一段示范里，夹爪向左移动了 5 厘米。两台机械臂可以完成同样的末端运动，但关节怎么转、相机里看到什么都可能不同。**LAP 想让视觉语言模型（VLM）从示范里学到这段运动的空间含义，再把逐步控制交给动作专家。** 它用 `move left 5 cm` 这样的文字监督 VLM，同时用逐步的数值动作训练连续控制。 [论文](https://arxiv.org/abs/2602.10556v2) · [项目主页](https://lap-vla.github.io/) · [官方代码](https://github.com/lihzha/lap)

{{< figure src="./paper-figure-1.png" link="./paper-figure-1.png" class="paper-figure-light" alt="LAP 原文图 1。左边是机器人动作预测和两帧运动问答，中间是语言动作预训练和动作专家，右边是零样本迁移、表征和模型规模实验。" >}}

*原文图 1。左边两种训练任务使用同样的动作描述格式。中间的橙色文字监督 VLM，灰色数值监督动作专家。* [Zha 等，原文图 1](https://arxiv.org/pdf/2602.10556v2#page=2)

## 1. 统一末端动作之后，还能改什么

「跨本体」指换一台机械臂，或者换了夹爪、腕部相机和控制配置。多本体预训练可以复用不同机器人的示范，采用末端执行器（EEF）位姿增量也能把控制量对齐。例如，两个数据集都可以用底座坐标下的末端位移表示「向左移动 5 厘米」。这样统一的是**动作空间**。同一个动作交给 VLM 时，可以写成自然语言，也可以经过 FAST（频域动作分词）编码成离散 token。这样改变的是**动作监督的表示**。 [论文 §1–2](https://arxiv.org/pdf/2602.10556v2#page=2) · [站内 FAST 笔记]({{< relref "/posts/fast/index.md" >}})

作者的假设是，VLM 已经在图文预训练中学过方向、物体关系和尺度，因此能从自然语言标签中复用这些知识。LAP-3B 从 PaliGemma-3B 初始化，在 Open X-Embodiment 和 MolmoAct 的现有机器人示范上继续训练。零样本描述的是部署到目标机器人时的实验条件，模型预训练本身仍使用大量示范。 [论文 §3.4、§4.1](https://arxiv.org/pdf/2602.10556v2#page=6)

## 2. 一段示范怎样变成两个训练目标

时刻 \(t\) 的观测 \(o_t=(I_t^1,\ldots,I_t^n,s_t)\) 包括多视角图像和机器人状态，\(\ell\) 是「把马克笔放进杯子」这样的任务指令。LAP-3B 的状态包含末端位置、连续的 6D 旋转表示和夹爪状态。训练时还知道接下来实际发生的示范，因此可以从同一个起点构造两种监督。 [论文 §3.1、§3.4](https://arxiv.org/pdf/2602.10556v2#page=4)

| 训练目标 | 来自示范的答案 | 监督谁 |
| --- | --- | --- |
| 语言动作 | 一段短轨迹的净运动，如 `move left 5 cm, close gripper` | VLM |
| 连续动作 | 逐步的末端位姿增量和夹爪指令 | 动作专家 |

给定窗口起点和终点的位置 \(p_t,p_{t+H}\) 与姿态矩阵 \(R_t,R_{t+H}\)，净平移在底座坐标下写成 \(p_{t+H}-p_t\)。如果用起始末端坐标表达，对位移乘上 \(R_t^\top\)。以下用 \(R_t\) 表示从末端到基座的旋转，并省略公开实现针对数据集做的轴向调整。起始末端坐标下的相对旋转是 \(R_t^\top R_{t+H}\)。 [论文 §3.2](https://arxiv.org/pdf/2602.10556v2#page=5) · [参考系变换源码](https://github.com/lihzha/lap/blob/3958d1466d5b92445b67de7d4202c19608ad4d56/src/lap/policies/transforms/frame_transforms.py#L21)

$$
\Delta p_{\mathrm{base}}=p_{t+H}-p_t,
\qquad
\Delta p_{\mathrm{eef}}=R_t^\top\Delta p_{\mathrm{base}}.
$$

$$
\Delta R_{\mathrm{eef}}=R_t^\top R_{t+H}.
$$

论文按 \(+x\) 向前、\(+y\) 向左、\(+z\) 向上的约定解释方向，在提示里标明参考系。平移用 `move`，滚转和俯仰用 `tilt`，偏航用 `rotate`。平移换算成整数厘米，旋转用度，末步夹爪指令写成 `open gripper` 或 `close gripper`。这是规则生成的标签，无需训练专用动作分词器。 [论文 §3.2、附录 B.4](https://arxiv.org/pdf/2602.10556v2#page=5) · [文本模板源码](https://github.com/lihzha/lap/blob/3958d1466d5b92445b67de7d4202c19608ad4d56/src/lap/policies/transforms/action_text.py#L46)

**采得越密，单步越小，为什么还能写出有意义的句子？** 公开配置的语言窗口默认是 1 秒，按各数据集的频率换算步数。以 DROID 的 15 Hz 为例，每步移动 2 毫米，单步换算并取整为 0 厘米，15 步同向累积则是 3 厘米。连续动作头的预训练窗口另设为 16 步。在 DROID 中它覆盖约 1.07 秒，且每步保留各自的数值目标。语言标签汇总的是净运动，来回移动可能抵消，逐步动作仍保留执行过程。 [语言窗口源码](https://github.com/lihzha/lap/blob/3958d1466d5b92445b67de7d4202c19608ad4d56/src/lap/datasets/base_dataset.py#L494) · [DROID 数据频率](https://github.com/lihzha/lap/blob/3958d1466d5b92445b67de7d4202c19608ad4d56/src/lap/datasets/utils/configs.py#L456) · [论文附录 B.2](https://arxiv.org/pdf/2602.10556v2#page=20)

## 3. 语言损失、流匹配和停止梯度

{{< figure src="./paper-figure-2.png" link="./paper-figure-2.png" class="paper-figure-light" alt="LAP 原文图 2。橙色 VLM 用交叉熵预测语言动作，紫色动作专家用流匹配生成连续动作，中间 sg 标出停止梯度。右侧是 DROID 轨迹生成的语言动作标签。" >}}

*原文图 2。左图的 Training only 标记动作文字的预测，VLM 的图文状态编码在部署时继续使用。右图的短句来自 DROID 示范。* [Zha 等，原文图 2](https://arxiv.org/pdf/2602.10556v2#page=4)

### 3.1 VLM 学习预测动作文字

记示范生成的语言标签为 token 序列 \(y=(y_1,\ldots,y_m)\)。训练时，第 \(i\) 项的条件包括当前观测 \(o_t\)、任务指令 \(\ell\) 和真实答案的前缀 \(y_{<i}\)。交叉熵提高真实答案在每一步的概率。这里用 \(y\) 简写论文式（1）里的语言动作。 [论文式（1）](https://arxiv.org/pdf/2602.10556v2#page=5)

$$
\mathcal L_{\mathrm{CE}}
=-\mathbb E_{(o_t,\ell,y)\sim\mathcal D}
\left[\sum_{i=1}^m\log p_\theta(y_i\mid o_t,\ell,y_{<i})\right].
$$

### 3.2 动作专家学习从噪声生成整段动作

\(a\) 是一个真实的连续动作块，\(z\) 是同形状的标准高斯噪声。按论文附录 B.8 的约定，\(\tau=0\) 对应噪声，\(\tau=1\) 对应真实动作。沿两者之间的线性路径取一个混合动作 \(x_\tau\)。对路径求导，得到这一对样本的目标速度 \(a-z\)。动作专家在观测和任务条件下拟合这个速度。 [论文附录 B.8](https://arxiv.org/pdf/2602.10556v2#page=21)

$$
z\sim\mathcal N(0,I),\qquad \tau\sim\mathcal U(0,1).
$$

$$
x_\tau=(1-\tau)z+\tau a,qquad
\frac{d x_\tau}{d\tau}=a-z.
$$

$$
\mathcal L_{\mathrm{FM}}
=\mathbb E\!\left[
\left\|v_\phi(x_\tau,\tau; o_t,\ell)-(a-z)\right\|_2^2
\right].
$$

$$
\mathcal L=\mathcal L_{\mathrm{FM}}+\lambda\mathcal L_{\mathrm{CE}}.
$$

论文给出的语言损失权重为预训练 \(\lambda=0.8\)、微调 \(\lambda=0.4\)。推理时从高斯噪声起步，对学到的速度场做数值积分，用终点 \(x_1\) 作为整段动作。 [论文附录 B.2、B.8](https://arxiv.org/pdf/2602.10556v2#page=20)

$$
x_0=z,\qquad
\frac{d x_\tau}{d\tau}=v_\phi(x_\tau,\tau;o_t,\ell).
$$

公开 JAX 实现的积分方向相反，从噪声端的 1 走到动作端的 0，因此目标速度写成 \(z-a\)，积分步长也取负值。把两个时间参数用 \(\tau\mapsto1-\tau\) 对应起来，速度符号就对上了。训练时间的采样也有差异，代码使用缩放后的 Beta 分布。 [训练目标源码](https://github.com/lihzha/lap/blob/3958d1466d5b92445b67de7d4202c19608ad4d56/src/lap/models/lap.py#L185) · [推理采样源码](https://github.com/lihzha/lap/blob/3958d1466d5b92445b67de7d4202c19608ad4d56/src/lap/models/lap.py#L605)

### 3.3 动作专家读到的是观测特征

注意力掩码和停止梯度各控制一件事。**注意力掩码**控制前向时能读取哪些 token。动作专家可读取图像、任务指令和状态的前缀特征，以及动作序列自己的特征。语言答案被掩码隔开。**停止梯度**控制反向时更新谁。图 2 的 `sg` 让流匹配损失更新动作专家，同时让 VLM 的动作学习来自语言损失。部署时，VLM 编码当前观测，动作专家根据这些表征生成数值动作，控制路径省去逐词生成语言答案的开销。 [论文 §3.3、附录 B.7](https://arxiv.org/pdf/2602.10556v2#page=6)

{{< figure src="./paper-figure-11.png" link="./paper-figure-11.png" class="paper-figure-light" alt="LAP 原文图 11 的注意力掩码。语言动作行可以看图像和提示状态，并因果地看其他语言 token。动作专家行可看输入前缀和动作专家序列。" >}}

*原文图 11。沿最下面一行看，动作专家能读取图像和提示状态列，语言动作列是被遮住的。* [Zha 等，原文图 11](https://arxiv.org/pdf/2602.10556v2#page=21)

## 4. 预训练、部署与真机实验

{{< figure src="./paper-figure-3.png" link="./paper-figure-3.png" class="paper-figure-light" alt="LAP 原文图 3。最左是预训练见过的 DROID，中间是 Kinova、定制 Franka 和 YAM，最右是三种未见机器人上的平均零样本任务成功率。" >}}

*原文图 3。右边的平均成功率汇总三种未见本体各自的两个任务。左边的 DROID 属于训练时见过的本体。* [Zha 等，原文图 3](https://arxiv.org/pdf/2602.10556v2#page=7)

- **零样本迁移。** 在 Kinova、定制 Franka 和 YAM 上，LAP-3B 的平均任务成功率约 **52%**，约为最强复刻基线的两倍。图 1 的 **0%** 指这组实验所测试的现成公开 VLA 检查点，图 3 中单独复刻训练的 π₀.₅ 和 π₀ 仍有一定成功率。每种本体测试两个任务，每项 20 次，成功要求完整完成任务。 [论文图 1、图 3 与 §4.1](https://arxiv.org/pdf/2602.10556v2#page=7)
- **下游微调。** 在 LIBERO 上，LAP-3B 微调 1 个 epoch 达到 78% 成功率，6 个 epoch 达到 96.8%。在 YAM 的挂胶带任务中，用 20 条示范达到约 50% 的**阶段进度评分**，同等进度下示范量约为基线的 40%。YAM 微调采用关节空间动作，预训练的统一控制表示仍是末端位姿增量。 [论文 §4.2](https://arxiv.org/pdf/2602.10556v2#page=9) · [附录 B.1](https://arxiv.org/pdf/2602.10556v2#page=19)
- **部署频率。** 论文报告在 RTX 4090 上达到 25 Hz 的执行性能。公开 DROID 客户端的动作发送循环限为 15 Hz，默认先执行 8 步，再请求下一段，理想情况下约每 0.53 秒重规划一次。动作发送间隔、模型请求间隔和训练标签窗口分别表示不同的时间尺度。 [论文 §3.3](https://arxiv.org/pdf/2602.10556v2#page=6) · [DROID 部署源码](https://github.com/lihzha/lap/blob/3958d1466d5b92445b67de7d4202c19608ad4d56/scripts/real_robot/shared.py#L350)

作者还用两帧运动问答联合训练 VLM。给当前图像和任务时，模型预测「接下来怎么动」。给前后两帧时，模型描述「刚才怎么动」。两种题可以共用 `move left 5 cm` 这样的答案。模型规模实验则用 Gemma3 的 4B、12B 和 27B 版本比较验证损失，观察到 LAP 的损失随规模扩大继续下降。 [论文 §4.4–4.5](https://arxiv.org/pdf/2602.10556v2#page=11)

这些结果支持在所测的单臂平台上，语言动作监督能让 VLM 学到更易迁移的控制表征。论文把高频反应控制、精细柔性物体操作和更异构的机器人列为后续探索方向。 [论文 §5](https://arxiv.org/pdf/2602.10556v2#page=12)
