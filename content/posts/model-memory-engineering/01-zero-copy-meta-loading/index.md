---
title: "在 10 GB 可用内存里塞进 7 GB VLA 模型：PyTorch Meta 初始化、零拷贝流式加载与权重共享实战"
date: 2026-12-08T22:30:00+08:00
draft: false
categories: ["大模型显存优化与低内存部署"]
tags: ["PyTorch", "显存优化", "零拷贝加载", "VLA", "端侧部署", "Jetson", "safetensors"]
description: "从 16 GB 统一内存机器人平台加载 OpenPi π₀.₅（6.96 GiB）直接 OOM 的真实压测出发，系统讲透 PyTorch meta 虚拟设备、safetensors 流式直读、assign=True 原位挂接、非持久化 Buffer 恢复、词表权重绑定与实测闭环。"
ShowToc: true
TocOpen: false
math: true
---

在一台物理内存 16 GB、扣除系统与传感器常驻进程后仅剩 **~10 GiB 可用空间** 的端侧机器人平台上，加载一个权重体积就有 **6.96 GiB（BF16，3.62B 参数）** 的 VLA 模型（OpenPi \(\pi_{0.5}\)），直接调用 `from_pretrained()` 会立刻触发 OOM。本文记录这次端侧压测的前因后果，并系统拆解一套把加载峰值从 **~14 GiB 压到 7.12 GiB** 的 PyTorch 工程方法：`torch.device("meta")` 空壳初始化、`safetensors` 流式直读、`load_state_dict(..., assign=True)` 原位挂接、非持久化 Buffer 恢复以及词表权重共享绑定。

<!--more-->

## 1. 前因：为什么非要在 16 GB 板子上硬塞一个 7 GB 模型？

这次改造不是为了炫技，而是源于一个非常务实的**端侧算力选型问题**：

团队准备将 3B+ 规模的具身大模型（以开源 `lerobot/pi05_libero_finetuned` 为统一基准，总参数量 `3.62B`，单次推理计算量约 `2.82 TFLOPs`）部署到机器人本体，业务上的闭环控制及格线是 **\(\ge 4\text{ FPS}\)**（即单次端到端延迟 \(\le 250\text{ ms}\)）。

在采购新算力模组之前，必须先回答一个绕不开的问题：**现有机器人本体上已经装着的 `NVIDIA Jetson Orin NX 16GB`（JetPack 6.0 / Ampere `sm_87` / 25W）到底能不能扛住？**

纸面估算只能定性，要有说服力就必须在真机上拿**完整真实权重**跑通端到端延迟测试。然而刚一动手，第一个拦路虎甚至不是“跑得慢”，而是**根本装不进去**。

### 1.1 先看真实内存账本：16 GB 为什么只剩 10 GB？

在一台正常运行的真机机器人上，先把物理内存摊开看一眼：

- **操作系统可见物理内存**：`15.29 GiB`（并非标称的 16 GiB）；
- **机器人本体常驻开销（`~4.4–6.0 GiB`）**：
  - 多路相机采集与推流（WebRTC / GStreamer）；
  - 实时定位建图（SLAM）；
  - 机械臂与底盘运动控制节点（`ros2_control` / 遥操与底层 SDK）；
  - Linux 内核、桌面环境与设备管理服务；
- **实际可分配给大模型的净余量**：满载状态下仅约 **`9.0–10.5 GiB`**。

### 1.2 端侧独有的隐蔽陷阱：统一内存 + `zram`

平时在桌面工作站或服务器（比如 64 GB 内存 + 24 GB 独立显存的显卡）上加载模型，CPU 内存和 GPU 显存是两张独立的桌子——CPU 侧临时多占 7 GB 拷贝一份，往往毫无感知。

但在 Jetson 这类嵌入式平台上，有两个特性会让峰值内存瞬间致命：

1. **统一内存（Unified Memory）**：CPU RAM 和 GPU VRAM 共用同一块 `15.29 GiB` LPDDR5 物理内存池。模型在 CPU 上读一份、再搬到 CUDA 上建一份，**两份都会同时扣在同一张 `10 GiB` 剩余预算里**；
2. **`zram` 不是硬盘 Swap**：Jetson 系统默认挂载的 `~7.6 GiB Swap` 往往是 **内存压缩交换区（`zram`）**，底层依然吃物理 RAM。一旦触发大量 Swap，压缩/解压会抢占 CPU 并拉爆延迟，更糟糕的是很容易直接触发 Linux OOM Killer，把机器人的关键业务进程一起拉下水。

## 2. 根因拆解：为什么 `from_pretrained()` 会直接爆内存？

把模型加载想象成“往一张只剩 `10 GiB` 空位的书桌上放一台 `7 GiB` 的机器”，平时直接调用 `PI05Policy.from_pretrained()`（或常见未做低内存优化的加载路径）时，底层通常会连续干两件最吃内存的事：

1. **先按配置实例化完整模型**：PyTorch 为每一层线性层、注意力矩阵和词表分配内存，并用默认初始化器填满随机数——**先占掉 `~7.0 GiB`**；
2. **再把硬盘里的 `model.safetensors` 读进内存并拷贝覆盖**：加载器将 `6.96 GiB` 权重读入临时字典，再用默认 `load_state_dict(..., assign=False)` 逐张量执行 `param.copy_(loaded)`——**再占掉 `~7.0 GiB`**。

在拷贝完成、临时 `state_dict` 被 Python GC 释放之前的那一瞬间，内存里**同时存在两份完整模型**：

$$
\text{默认峰值内存} \approx 7.0\text{ GiB（随机空模型）} + 7.0\text{ GiB（权重副本）} = 14.0\text{ GiB} > 10.0\text{ GiB}
$$

如果模型还存在未共享绑定的词表副本，峰值甚至会冲到 `~15 GiB`。结果毫无悬念：还没走到第一行前向推理，进程就先被 OOM 拍死了。

![默认加载与零拷贝流式加载的峰值内存对比](./loading-peak-comparison.svg)

## 3. 破局方案：把峰值从 14 GiB 压到 7.12 GiB 的 5 步链路

既然物理权重本身就是 `6.96 GiB`（BF16），我们的目标非常明确：**让内存中自始至终只存在 1 份权重，不分配随机数、不经 CPU 二次中转、不留重复词表副本。**

整套工程方案拆成 5 步，每一步都对应一个具体的 PyTorch 机制或真实踩坑点：

![PyTorch 零拷贝流式加载与权重共享 5 步工程链路](./zero-copy-pipeline.svg)

### 3.1 第 1 招：`torch.device("meta")` 搭“空气骨架”（0 字节占位）

PyTorch 提供了一个特殊的虚拟设备——**`meta` 设备**。在 `with torch.device("meta"):` 上下文里实例化模型时：

- PyTorch 会照常构建完整的 `nn.Module` 模块树，记录每一个参数和 Buffer 的 `shape`、`dtype`、`stride` 和 `requires_grad`；
- 但底层**不分配任何真实内存或显存（存储占用为 0 字节）**，也完全跳过耗时的随机权重初始化计算。

这一步直接把原本“第 1 份 7 GiB 随机权重”归零，加载速度也跟着快了一大截。

### 3.2 第 2 招：`safetensors` 流式直读 CUDA + `assign=True` 原位挂接

有了 0 字节骨架之后，接下来要解决“怎么把硬盘里的权重直接挂上去，且只占 1 份空间”：

1. **用 `safetensors.safe_open(..., device="cuda")` 直读目标设备**：
   相比传统的 `torch.load()`（基于 Pickle，反序列化过程容易先在 CPU 侧构造整包对象再拷贝到 GPU），`safetensors` 在文件头直接索引了每个张量的字节偏移和形状，可以逐张量读入目标设备（在 Jetson 统一内存上直接进入 CUDA 可见页，跳过额外的 CPU → GPU 搬运副本）。
2. **用 `load_state_dict(..., strict=False, assign=True)` 原位替换指针**：
   这是 PyTorch 2.1+ 引入的关键参数，也是 `meta` 初始化能落地的核心拼图：
   - 当 `assign=False`（默认）时，PyTorch 会调用 `dst.copy_(src)` 往原有内存里抄数据——不仅需要两份内存，遇到 `meta` 张量还会直接报错 `Cannot copy out of meta tensor; no data!`；
   - 当 `assign=True` 时，PyTorch 直接把模块的 `_parameters[name]` 引用替换成 `state_dict` 里刚读出来的张量对象本身，**全程零拷贝（Zero-Copy）**。
3. **随手 `del` + `gc.collect()`**：在 key 映射重命名（如补齐 `model.` 前缀）和 `load_state_dict` 完成后，立刻释放临时字典引用，避免 Python 容器把不用的张量拖在内存里。

### 3.3 第 3 招：词表共享权重绑定（Weight Tying），再硬抠出 0.981 GiB

跑通前两步后，一做前向推理往往会立刻遇到第二个坑：模型提示语言主干的 `embed_tokens.weight` 依然留在 `meta` 设备上！

背后的原因非常值得搞懂：

- 在 Gemma / PaliGemma 架构中，开头的**输入词嵌入层**（`embed_tokens`，把 token ID 映射成向量）和结尾的**输出投影头**（`lm_head`，把隐藏向量投影回词表概率）共享**同一张词表矩阵**；
- 我们实测查看 `lerobot/pi05_libero_finetuned` 的 `model.safetensors`（共 812 个张量），其中 `paligemma.lm_head.weight` 的精确形状为 **`(257152, 2048)`（BF16）**，单这一张表就占：

$$
257152 \times 2048 \times 2\text{ bytes} = 1{,}053{,}294{,}592\text{ bytes} \approx \mathbf{0.981\text{ GiB}}
$$

- 而 `safetensors` 格式在设计上**禁止两个 key 指向同一块内存别名**（防止反序列化语义歧义），因此保存 checkpoint 时故意省略了重复的 `embed_tokens.weight`，只存了一份 `lm_head.weight`，指望框架在加载结束时调用 `tie_weights()` 重新绑回去。

如果我们自己走 `meta` + `safe_open` 路径而绕开了 `from_pretrained()` 的收尾逻辑：
- 忘了重绑 → 首次前向直接崩在 `meta tensor` 上；
- 傻傻地重新初始化或克隆一份 → 显存平白多涨 **`0.981 GiB`**（从 `7.12 GiB` 飙升到 `8.10 GiB`）；
- **正确做法**：一行指针绑定，**0 字节额外开销**：

```python
pg = policy.model.paligemma_with_expert.paligemma
if pg.model.language_model.embed_tokens.weight.device.type == "meta":
    pg.model.language_model.embed_tokens.weight = pg.lm_head.weight
```

### 3.4 隐蔽大坑：被 `meta` 遗忘的非持久化 Buffer

比共享权重更隐蔽、杀伤力更大的是 **非持久化 Buffer（`persistent=False`）**。

在 PyTorch / Hugging Face Transformers 中，像视觉编码器的位置索引 `position_ids`、旋转位置编码（RoPE）的频率表 `inv_freq` 这类可由超参公式确定生成的常量，注册时通常带有 `persistent=False`——**它们不会保存在 `model.safetensors` 里**。

当你用 `with torch.device("meta"):` 建模型时，这些非持久化 Buffer 在 `load_state_dict(..., assign=True)` 结束后，仍然停留在 `meta` 设备上！我们在实测和后续单模块 ONNX 导出时，亲眼踩到了两个极具代表性的坑：

1. **不能统一转成 `float32`**：如果把 `position_ids` 错建成 `float32`，送进 `nn.Embedding` 查找（或在导出 ONNX 时）会立刻报 `FloatTensor` 类型错误；必须保留每个 Buffer 原本的 `b.dtype`；
2. **绝不能盲目填 `torch.zeros()`**：如果图省事把 `position_ids` 或 RoPE 的 `inv_freq` 全填成 0，**程序可能完全不报错，但位置编码已经彻底失效**，模型会静默输出毫无意义的垃圾动作！

正确做法是遍历所有模块的 `_buffers`，专门对这两类常见 Buffer 按原始定义与原始 `dtype` 重建：

- `position_ids` → `torch.arange(b.shape[-1], dtype=b.dtype, device="cuda").view(b.shape)`
- `inv_freq`（标准 RoPE 频率）→ 按公式计算并还原 `dtype`：

$$
\text{inv\_freq}_i = \frac{1}{\text{rope\_theta}^{\,2i / d}}, \quad i = 0, 1, \dots, \frac{d}{2} - 1
$$

### 3.5 真机安全护栏：给测试脚本贴上“优先牺牲”标签

在跑着真实机械臂控制栈的端侧设备上做极限内存测试，还有一条极其重要的 Linux 工程习惯：在脚本入口第一行调整自己的 OOM 优先级：

```python
try:
    with open("/proc/self/oom_score_adj", "w") as f:
        f.write("1000")
except Exception:
    pass
```

Linux 内核在内存耗尽触发 OOM Killer 时，会根据每个进程的 `oom_score`（受 `oom_score_adj` 调节，范围 `-1000` 到 `1000`）挑选牺牲品。把压测脚本拉满到 **`1000`**，相当于告诉内核：“万一内存真撑爆了，**第一时间杀我，绝对别动正在控机械臂和传感器的系统服务**。”

## 4. 完整可复用加载代码

下面这段代码提炼自我们在 `Jetson Orin NX 16GB`（PyTorch 2.3 + `lerobot 0.4.4`）上实测跑通的真实加载函数，去掉了无关压测框架，核心思路可直接迁移到其他基于 `safetensors` 的 LLM / VLM / VLA 模型：

```python
import gc
import time
import torch
from safetensors import safe_open
from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies.pi05 import PI05Policy

# 1. 真机安全护栏：若发生内存溢出，确保 OOM Killer 优先终止测试进程
try:
    with open("/proc/self/oom_score_adj", "w") as f:
        f.write("1000")
except Exception:
    pass


def load_pi05_zero_copy(model_dir: str, sf_path: str):
    t0 = time.perf_counter()

    # 2. 用 meta 虚拟设备搭空壳（0 字节内存占用）
    cfg = PreTrainedConfig.from_pretrained(model_dir)
    cfg.compile_model = False
    cfg.gradient_checkpointing = False
    cfg.device = "meta"
    with torch.device("meta"):
        policy = PI05Policy(cfg)
    policy.config.device = "cuda"

    # 3. 通过 safetensors 流式直读入 CUDA（全程单份权重，跳过 CPU 副本）
    sd = {}
    with safe_open(sf_path, framework="pt", device="cuda") as f:
        for k in f.keys():
            sd[k] = f.get_tensor(k)

    fixed = policy._fix_pytorch_state_dict_keys(sd, policy.config)
    del sd
    gc.collect()

    remapped = {
        (k if k.startswith("model.") else f"model.{k}"): v
        for k, v in fixed.items()
    }
    del fixed
    gc.collect()

    # 4. assign=True 原位挂接张量指针，不做 copy_()
    missing, unexpected = policy.load_state_dict(
        remapped, strict=False, assign=True
    )
    del remapped
    gc.collect()

    # 5. 按原始 dtype 恢复非持久化 meta Buffer（position_ids / RoPE inv_freq）
    for _, mod in policy.named_modules():
        for name, b in list(mod._buffers.items()):
            if b is not None and b.device.type == "meta":
                if name == "position_ids":
                    mod._buffers[name] = torch.arange(
                        b.shape[-1], dtype=b.dtype, device="cuda"
                    ).view(b.shape)
                elif name == "inv_freq":
                    dim = b.shape[0] * 2
                    base = getattr(getattr(mod, "config", None), "rope_theta", 10000.0)
                    inv_freq = 1.0 / (
                        base ** (torch.arange(0, dim, 2, dtype=torch.float32, device="cuda") / dim)
                    )
                    mod._buffers[name] = inv_freq.to(b.dtype)
                else:
                    mod._buffers[name] = torch.zeros(
                        b.shape, dtype=b.dtype, device="cuda"
                    )

    # 6. 手动重绑词表共享权重（省下 0.981 GiB 显存）
    pg = policy.model.paligemma_with_expert.paligemma
    if pg.model.language_model.embed_tokens.weight.device.type == "meta":
        pg.model.language_model.embed_tokens.weight = pg.lm_head.weight

    policy.eval()
    torch.cuda.synchronize()
    print(
        f"Loaded in {time.perf_counter() - t0:.2f}s | "
        f"CUDA alloc={torch.cuda.memory_allocated() / 1024**3:.2f} GiB | "
        f"missing={len(missing)}, unexpected={len(unexpected)}"
    )
    return policy
```

> **提示**：如果你用的是新版 Hugging Face `transformers` 或 `accelerate` 的通用模型，日常也可以直接传 `low_cpu_mem_usage=True`（底层原理正是 `init_empty_weights()` + 逐层加载 + 自动 `tie_weights()`）。但在具身智能仓库（如自定义包装的 `LeRobot` 策略、魔改的多模态分支）里，高层封装常常没有透传这些优化或直接写了默认构造路径——掌握上面这套手写底层链路，就能在任何魔改代码库里精准控内存。

## 5. 后果与实测闭环：硬塞进去了，然后呢？

这套改造不仅让 6.96 GiB 的真实权重稳稳跑进了 16 GB 统一内存，还帮我们拿到了非常有说服力的实测结论。

### 5.1 显存与延迟实测数据（Jetson Orin NX 16GB / 25W）

我们在保持底盘与机械臂安全控制服务始终运行的前提下，分别测试了**业务满载状态**（同时跑相机推流 + SLAM + 业务 SDK）和**空载 A/B 对照**（仅暂停推流、SLAM 与上层 SDK）：

| 测试工况 | 峰值 CUDA 显存 | 系统已用 / 剩余内存 | `zram` 交换占用 | 单次端到端耗时（频率） | 耗时拆解（视觉 / Prefill / 10 步去噪） |
| --- | :---: | :---: | :---: | :---: | --- |
| **满载状态（BF16）** | **7.12 GiB** | `14.01 / 1.28 GiB` | `1.65 GiB` | **`2,099.4 ± 20.0 ms` (`0.48 Hz`)** | `180.1` / `993.8` / `923.9 ms` |
| **空载对照（BF16）** | **7.12 GiB** | `12.51 / 2.78 GiB` | 低 | **`1,736.8 ± 16.8 ms` (`0.58 Hz`)** | `156.4` / `889.4` / `689.7 ms` |

为了确认手写 `meta` 加载、Buffer 恢复和共享绑定没有引入任何数值错误，我们还做了两项验真：

1. **有限性检查**：输出动作张量全部有限（无 `NaN` / `Inf`）；
2. **交叉精度一致性检查**：在同一固定随机噪声输入下，对比 `BF16 eager` 与 `FP16 autocast (SDPA)` 的最终动作块，余弦相似度达到 **`0.999794`**，证明模型计算链路完全正确。

### 5.2 从数据里挖出的三个硬结论

1. **加载优化已逼近物理极限**：`6.96 GiB` 的磁盘权重，跑完整个前向推理（含 KV Cache 与激活值）的峰值 CUDA 分配仅 **`7.12 GiB`**，几乎榨干了每一兆空间；
2. **统一内存上的带宽抢占肉眼可见**：暂停后台相机流与 SLAM 后，虽然显存峰值不变，但**动作专家 10 步去噪耗时从 `923.9 ms` 骤降到 `689.7 ms`（直接提速 25.4%）**。因为多步去噪是典型的访存带宽敏感阶段（Memory-Bound），相机 DMA 和后台进程都在和 GPU 抢同一条 `102.4 GB/s`（实测 D2D `68.5–74.9 GB/s`）的 LPDDR5 总线；
3. **为硬件选型拍板提供了铁证**：即便经过极限内存改造，原生 PyTorch 延迟依然高达 `1.74–2.10 s`（`0.48–0.58 Hz`），且系统仅剩 `1.28 GiB` 余量、已处于 OOM 边缘。进一步将仅占全模型 `15.5%` 计算量的 SigLIP 视觉编码器单独导出为 TensorRT 8.6 FP16 引擎实测，单模块 GPU 计算耗时就已经达到 `143.5 ms`——彻底排除了“纯靠引擎优化就能让 16 GB Orin NX 跨过 4 FPS（≤250 ms）门槛”的幻想，从而明确了下一代端侧算力底座的硬门槛（**内存 \(\ge 32\text{–}64\text{ GB}\)、带宽 \(\ge 200\text{ GB/s}\)**）。

> 工程上经常有一种误解：觉得“优化完还是跑不到 4 FPS，那这通改造是不是白做了？”恰恰相反——**没有这次零拷贝加载，压测脚本在启动阶段就死在 OOM 上，根本拿不到可复现的真实瓶颈数据。** 工程优化的价值，既可以是把可行方案推上线，也可以是用无可辩驳的真机数据快速证伪一条走不通的路。

## 6. 速查清单：下次遇到大模型加载 OOM 怎么排查？

以后在任何受限显存/统一内存设备上部署大模型时，可以直接按这张清单逐条检查：

1. **先算“物理下限”**：核对权重文件真实大小（`ls -lh *.safetensors`）与系统真实可用内存（看 `MemAvailable`，别被 `zram` Swap 迷惑）；如果可用内存小于 **2 倍权重大小**，默认 `from_pretrained()` 大概率 OOM；
2. **切断随机初始化**：使用 `with torch.device("meta"):`（或框架的 `init_empty_weights()` / `low_cpu_mem_usage=True`），确认加载前模型显存为 `0 B`；
3. **确认单份直读 + 原位挂接**：优先使用 `safetensors` 直接指定目标 `device`，配合 `load_state_dict(..., assign=True)`，加载后立刻释放临时字典引用；
4. **扫一遍残留的 `meta` 张量**：加载完后必须写断言遍历 `named_parameters()` 与 `named_buffers()`，检查两类漏网之鱼——**共享权重（如 `embed_tokens` / `lm_head`）** 和 **非持久化 Buffer（如 `position_ids` / `inv_freq`）**，严禁盲目全填 0 或改坏 `dtype`；
5. **在真机上加 `oom_score_adj = 1000`**：把压测脚本设为最高 OOM 优先级，守住机器人底盘与机械臂控制进程的安全底线。

---

## 站内关联阅读

- **所属专栏**：[大模型显存优化与低内存部署（专栏目录）]({{< relref "/posts/model-memory-engineering/_index.md" >}})
- **姊妹专栏**：[端侧算力芯片与推理加速（专题目录）]({{< relref "/posts/edge-inference/_index.md" >}})
  - [第一篇｜端侧推理算力前置基础：FLOPs、TOPS、内存带宽与统一内存]({{< relref "/posts/edge-inference/01-compute-basics/index.md" >}})
  - [第二篇｜GPU 执行机制与 CUDA Graph 前置基础：从显存层级、SM/Tensor Core、算子融合到静态执行图]({{< relref "/posts/edge-inference/02-gpu-execution-and-cuda-graph/index.md" >}})
  - [第三篇｜端侧推理加速入门：从 PyTorch BF16 到量化、ONNX 与 TensorRT]({{< relref "/posts/edge-inference/03-quantization-onnx-tensorrt/index.md" >}})
  - [第四篇｜VLA 端侧量化实战与 OpenPi 编译踩坑：从 Jetson 环境、校准漂移到脚本精读]({{< relref "/posts/edge-inference/04-openpi-thor-quantization-practice/index.md" >}})
- **算法推理机制**：[π₀ 的 KV cache 到底缓存了什么？]({{< relref "/posts/pi0-kv-cache/index.md" >}})
