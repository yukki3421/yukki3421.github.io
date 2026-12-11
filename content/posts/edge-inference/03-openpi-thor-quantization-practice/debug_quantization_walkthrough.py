#!/usr/bin/env python3
"""
=============================================================================
【手把手调试脚本】一步步看透 AI 模型“量化 + 校准 + 推理 + 精度对比”全流程
=============================================================================

这个脚本不需要显卡、不需要装 PyTorch/TensorRT，只用纯 Python + NumPy，
用一个小巧的 2 层“迷你版 pi05”（4维特征 -> 4维隐藏层 -> 3维机械臂动作），
把官方 openpi_on_thor 里的核心流程 1-to-1 拆开给你看！

👉 推荐两种学习玩法：
  1. 【IDE 断点单步调试（最推荐！）】
     在下面标有 "# 🔴 断点 1" ~ "# 🔴 断点 6" 的行号左侧点上红点，
     按 F5 启动调试，然后一路按 F10 单步执行，边走边盯左侧“变量(Variables)”面板！
  2. 【终端交互运行（按回车一步步看）】
     python debug_quantization_walkthrough.py
     （如果想一口气跑完不暂停：python debug_quantization_walkthrough.py --no-pause）
"""

import argparse
import sys
import numpy as np

np.set_printoptions(precision=4, suppress=True, linewidth=120)


# =============================================================================
# 工具函数：精度对比（对应官方 pi05_inference.py 里的 compare_outputs）
# =============================================================================
def compare_accuracy(ref: np.ndarray, test: np.ndarray, label: str):
    """对比【量化/加速后输出】和【原版标准答案】差多少。"""
    r = ref.astype(np.float64).reshape(-1)
    t = test.astype(np.float64).reshape(-1)

    # 1. 余弦相似度（Cosine Similarity）：1.0 表示方向完全一致，通常要求 >= 0.99
    denom = (np.linalg.norm(r) * np.linalg.norm(t)) + 1e-12
    cos_sim = float(np.dot(r, t) / denom)

    # 2. 平均绝对误差（MAE）和 最大误差（Max Error）
    diff = np.abs(r - t)
    mae = float(np.mean(diff))
    max_err = float(np.max(diff))

    print(f"  📊 [{label}]")
    print(f"     原版标准答案 : {np.round(ref, 4)}")
    print(f"     当前输出结果 : {np.round(test, 4)}")
    print(f"     余弦相似度   : {cos_sim:.6f}  (越接近 1.0 越好，通常要求 >= 0.99)")
    print(f"     平均误差 MAE : {mae:.6f}  | 最大误差 Max : {max_err:.6f}")
    return cos_sim, mae, max_err


# =============================================================================
# 核心数学：对称 INT8 量化 (Q) 与 反量化 (DQ)
# （FP8 / NVFP4 原理完全一样，只是格子从 -127~127 换成了浮点刻度）
# =============================================================================
def calc_scale(amax: float) -> float:
    """已知这一层数值最大绝对值 amax，算出最合身的缩放尺子 scale。
    映射关系：真实小数 ≈ 整数值 * scale  <=>  整数值 = round(真实小数 / scale)
    """
    return max(float(amax), 1e-8) / 127.0


def quantize_int8(x_float: np.ndarray, scale: float) -> np.ndarray:
    """【Q 节点（Quantize）】：把小数压成 -127 ~ +127 的 INT8 整数。
    ⚠️ 注意 clip(-127, 127)：超过量程的数会被硬生生截断砍平！
    """
    scaled = x_float / scale
    rounded = np.round(scaled)
    clipped = np.clip(rounded, -127, 127)
    return clipped.astype(np.int8)


def dequantize_int8(x_int8: np.ndarray, scale: float) -> np.ndarray:
    """【DQ 节点（Dequantize）】：把 INT8 整数乘回 scale，还原成近似小数。"""
    return x_int8.astype(np.float32) * scale


def pause(enabled: bool, next_hint: str):
    if enabled:
        input(f"\n⏸️  按 Enter 键继续 -> {next_hint} ...")


def main():
    parser = argparse.ArgumentParser(description="手把手单步调试量化与校准流程")
    parser.add_argument("--no-pause", action="store_true", help="不暂停，一口气跑完")
    args = parser.parse_args()
    # 如果你在 IDE 里按 F5 打断点调试（兼容 Python 3.12+ debugpy PEP 669），自动关闭回车暂停，完全由你的红点控制节奏！
    in_debugger = (sys.gettrace() is not None) or ("debugpy" in sys.modules) or ("pydevd" in sys.modules)
    do_pause = (not args.no_pause) and (not in_debugger)

    rng = np.random.default_rng(42)

    print("=" * 72)
    print("🚀 迷你版 pi05 量化与校准【单步调试实验室】")
    print("=" * 72)

    # =========================================================================
    # 第 1 步：构造一个 2 层“迷你版 pi05”并跑出【原版标准答案】
    # （对应官方 pi05_inference.py 的 PyTorch BF16 基准）
    # =========================================================================
    print("\n【第 1 步】原版浮点模型（FP32/BF16）推理 —— 拿到标准答案")

    # 两层真实范围的小数权重（4->4 隐藏层，4->3 输出机械臂动作 [dx, dy, gripper]）
    W1 = np.array([
        [ 0.42, -0.31,  0.18,  0.27],
        [-0.25,  0.51, -0.14,  0.33],
        [ 0.19,  0.22, -0.46, -0.11],
        [-0.38, -0.15,  0.29,  0.44],
    ], dtype=np.float32)

    W2 = np.array([
        [ 0.55, -0.28,  0.36],
        [-0.41,  0.49, -0.17],
        [ 0.23,  0.34, -0.52],
        [-0.19, -0.37,  0.45],
    ], dtype=np.float32)

    # 模拟 1 帧真实桌面相机提出来的特征（数值范围大约在 -0.5 ~ +0.5）
    x_test = np.array([0.32, -0.41, 0.25, 0.18], dtype=np.float32)

    # 🔴 断点 1：停在这里！在变量栏看看 W1、W2、x_test 全是精细小数
    h1_ref = np.maximum(0.0, x_test @ W1)   # 第 1 层：矩阵乘 + ReLU 激活
    y_ref = h1_ref @ W2                      # 第 2 层：矩阵乘 -> 输出 3 维动作

    print(f"  输入特征 x_test : {x_test}")
    print(f"  第1层输出 h1_ref: {h1_ref}")
    print(f"  原版标准动作 y_ref: {y_ref}  <-- 记住这个标准答案！")
    pause(do_pause, "第 2 步：反面教材（不校准直接强转 INT8 会发生什么？）")

    # =========================================================================
    # 第 2 步：反面教材 —— 为什么不能直接 model.to(int8) 或瞎猜范围？
    # =========================================================================
    print("\n【第 2 步】反面教材：不量化直接强转 int8 / 瞎猜量程")

    # 反面教材 A：直接把小数强制转成 int8（小数点后全被砍掉！）
    # 🔴 断点 2：单步看 W1_naive 和 y_naive，亲眼看它们全部归零！
    W1_naive = W1.astype(np.int8)
    W2_naive = W2.astype(np.int8)
    y_naive = np.maximum(0.0, x_test.astype(np.int8) @ W1_naive) @ W2_naive
    print("  ❌ 惨剧 A（直接 .astype(int8) 砍小数点）：")
    print(f"     W1 强转 int8 后第一行变成了: {W1_naive[0]} （全变成 0 了！）")
    compare_accuracy(y_ref, y_naive.astype(np.float32), "直接强转 int8")

    # 反面教材 B：不做校准，随便瞎猜一个超大范围 amax = 100.0
    bad_scale = calc_scale(100.0)  # scale = 100 / 127 = 0.7874（尺子太大！）
    x_bad_q = quantize_int8(x_test, bad_scale)   # 0.32 / 0.7874 = 0.4 -> 四舍五入成 0!
    W1_bad_q = quantize_int8(W1, bad_scale)
    h1_bad = np.maximum(0.0, dequantize_int8(x_bad_q, bad_scale) @ dequantize_int8(W1_bad_q, bad_scale))
    y_bad = dequantize_int8(quantize_int8(h1_bad, bad_scale), bad_scale) @ dequantize_int8(quantize_int8(W2, bad_scale), bad_scale)
    print(f"\n  ❌ 惨剧 B（没校准，瞎猜 amax=100 -> scale={bad_scale:.4f}）：")
    print(f"     输入 x_test 压缩后变成了: {x_bad_q} （小数字全被压成 0 或 ±1！）")
    compare_accuracy(y_ref, y_bad, "瞎猜 amax=100 量化")
    pause(do_pause, "第 3 步：正式量化第 1 环 —— 权重量化（不需要校准数据）")

    # =========================================================================
    # 第 3 步：权重量化（Weight Quantization）
    # 权重是训练完就固定不变的，直接扫一遍就能算出精确 scale，不需要校准图！
    # =========================================================================
    print("\n【第 3 步】权重量化：把固定不变的小数权重 W1 / W2 压成 INT8")

    # 🔴 断点 3：逐行看 w1_amax -> w1_scale -> W1_int8 -> W1_dq
    w1_amax = float(np.max(np.abs(W1)))
    w1_scale = calc_scale(w1_amax)
    W1_int8 = quantize_int8(W1, w1_scale)       # 真正存进芯片里的 8 位整数（体积减半！）
    W1_dq = dequantize_int8(W1_int8, w1_scale)  # 还原成小数看看误差有多小

    w2_amax = float(np.max(np.abs(W2)))
    w2_scale = calc_scale(w2_amax)
    W2_int8 = quantize_int8(W2, w2_scale)
    W2_dq = dequantize_int8(W2_int8, w2_scale)

    print(f"  W1 最大值 amax={w1_amax:.4f} -> scale={w1_scale:.6f} (相当于放大 {1/w1_scale:.1f} 倍)")
    print(f"  W1 原版第一行   : {W1[0]}")
    print(f"  W1_int8 第一行  : {W1_int8[0]}   <-- 变成纯整数存进芯片！")
    print(f"  W1 还原后第一行 : {W1_dq[0]}   <-- 还原误差仅 {np.max(np.abs(W1[0]-W1_dq[0])):.4f}！")
    pause(do_pause, "第 4 步：核心环节 —— 校准 Calibration（对应 calibration_data.py）")

    # =========================================================================
    # 第 4 步：校准（Calibration）—— 对应 official calibration_data.py
    # 拿 32 帧真实输入空跑一遍原版模型，只“偷看”每层激活值（中间结果）的真实最大值！
    # 注意：这里不改任何权重，也不是重新训练！
    # =========================================================================
    print("\n【第 4 步】校准 Calibration：喂 32 帧真实样本，偷看每层激活值范围")

    # 模拟从 LIBERO 数据集均匀抽出的 32 帧真实输入（范围都在约 -0.55 ~ +0.55）
    calib_samples = rng.uniform(-0.55, 0.55, size=(32, 4)).astype(np.float32)

    # 初始化两个“最大值记录器”（对应 ModelOpt 里的 TensorQuantizer.enable_calib()）
    act1_amax = 0.0   # 记录第 1 层输入 x 见过的最大绝对值
    act2_amax = 0.0   # 记录第 2 层输入 h1 见过的最大绝对值

    # 🔴 断点 4：进这个 for 循环单步走 2~3 次，盯着 act1_amax 和 act2_amax 一点点涨大！
    for i, x_sample in enumerate(calib_samples):
        # 1) 偷看第 1 层输入 x 的最大值
        cur_max1 = float(np.max(np.abs(x_sample)))
        act1_amax = max(act1_amax, cur_max1)

        # 2) 用原版权重跑一遍第 1 层，偷看中间特征 h1 的最大值
        h1_sample = np.maximum(0.0, x_sample @ W1)
        cur_max2 = float(np.max(np.abs(h1_sample)))
        act2_amax = max(act2_amax, cur_max2)

        if i < 4 or i == 31:
            print(f"  样本 #{i+1:02d}: 本帧 max1={cur_max1:.4f}, max2={cur_max2:.4f} -> 累计 act1_amax={act1_amax:.4f}, act2_amax={act2_amax:.4f}")

    # 校准结束！冻结算出每层激活值的专属 scale（对应 disable_calib() + enable_quant()）
    act1_scale = calc_scale(act1_amax)
    act2_scale = calc_scale(act2_amax)

    print(f"\n  ✅ 32 帧校准完成！量身定制好的“尺子”已定死：")
    print(f"     第1层输入: act1_amax={act1_amax:.4f} -> act1_scale={act1_scale:.6f} (放大 {1/act1_scale:.1f} 倍)")
    print(f"     第2层输入: act2_amax={act2_amax:.4f} -> act2_scale={act2_scale:.6f} (放大 {1/act2_scale:.1f} 倍)")
    pause(do_pause, "第 5 步：看懂 ONNX Q/DQ 节点 vs TensorRT 硬件真整数计算")

    # =========================================================================
    # 第 5 步：推理实战 —— 对比【ONNX 里的 Q/DQ 视角】vs【TensorRT 芯片里的纯整数视角】
    # 对应 pytorch_to_onnx.py (插 Q/DQ 节点) + build_engine.sh (编译成真整数引擎)
    # =========================================================================
    print("\n【第 5 步】真正推理！看两种完全等价的视角：")

    # --- 视角 A：pytorch_to_onnx.py 导出的 ONNX 文件里长啥样（Q/DQ 伪量化图） ---
    x_dq = dequantize_int8(quantize_int8(x_test, act1_scale), act1_scale)
    h1_qdq = np.maximum(0.0, x_dq @ W1_dq)
    h1_dq = dequantize_int8(quantize_int8(h1_qdq, act2_scale), act2_scale)
    y_qdq = h1_dq @ W2_dq

    # --- 视角 B：TensorRT 编译成 .engine 后，芯片硬件里真正干的活（纯整数矩阵乘！） ---
    # 🔴 断点 5：停在这里！亲眼看 int32 累加器如何把 (x_int8 @ W1_int8) 算得又快又准！
    x_int8 = quantize_int8(x_test, act1_scale)
    # 芯片里的 INT8 Tensor Core 直接拿两个 int8 矩阵相乘，累加到 int32（完全不碰小数！）
    acc1_int32 = x_int8.astype(np.int32) @ W1_int8.astype(np.int32)
    # 算完矩阵乘后，统一乘一次 (act1_scale * w1_scale) 缩回小数，再过 ReLU
    h1_trt = np.maximum(0.0, acc1_int32.astype(np.float32) * (act1_scale * w1_scale))

    h1_int8 = quantize_int8(h1_trt, act2_scale)
    acc2_int32 = h1_int8.astype(np.int32) @ W2_int8.astype(np.int32)
    y_trt = acc2_int32.astype(np.float32) * (act2_scale * w2_scale)

    print(f"  [视角 B 硬件内部] x_int8 = {x_int8}")
    print(f"  [视角 B 硬件内部] 纯整数矩阵乘 acc1_int32 = x_int8 @ W1_int8 = {acc1_int32}")
    print(f"  视角 A (ONNX Q/DQ) 与 视角 B (TRT 整数核) 最大差异: {np.max(np.abs(y_qdq - y_trt)):.8f}（完全等价！）")
    compare_accuracy(y_ref, y_trt, "校准正常后的 TRT INT8 推理")
    pause(do_pause, "第 6 步：现场复现跨场景校准分布漂移翻车现场！")

    # =========================================================================
    # 第 6 步：现场复现“校准集与部署场景分布不一致”有多惨！
    # =========================================================================
    print("\n【第 6 步】现场复现翻车现场：用 LIBERO 校准的尺子，去跑量程翻倍的 DROID 画面！")

    # 模拟 DROID 真实场景画面：某个关键通道数值比 LIBERO 大了 7 倍（比如强光/新视角）
    x_droid = np.array([0.40, 3.80, -0.50, 0.30], dtype=np.float32)

    # 先算 DROID 原版浮点标准答案
    y_droid_ref = np.maximum(0.0, x_droid @ W1) @ W2

    # 现在错误地套用刚才拿 LIBERO 量出来的窄尺子 (act1_scale, act2_scale)！
    # 🔴 断点 6：盯着看 x_droid / act1_scale 被 clip(-127, 127) 硬生生砍平的过程！
    x_droid_raw_scaled = x_droid / act1_scale              # 超过 ±600 了！
    x_droid_int8_clipped = quantize_int8(x_droid, act1_scale)  # 全被砍死在 ±127！
    h1_droid_trt = np.maximum(0.0, (x_droid_int8_clipped.astype(np.int32) @ W1_int8.astype(np.int32)) * (act1_scale * w1_scale))
    h1_droid_int8 = quantize_int8(h1_droid_trt, act2_scale)
    y_droid_wrong = (h1_droid_int8.astype(np.int32) @ W2_int8.astype(np.int32)) * (act2_scale * w2_scale)

    print(f"  DROID 真实输入 x_droid       : {x_droid}")
    print(f"  除以 LIBERO 尺子后本应是     : {np.round(x_droid_raw_scaled, 1)}")
    print(f"  但 INT8 只能装 ±127 被砍平为 : {x_droid_int8_clipped}  <-- 信息严重截断失真！")
    compare_accuracy(y_droid_ref, y_droid_wrong, "❌ 拿 LIBERO 尺子硬套 DROID（截断翻车）")

    # 如果改用 DROID 自己场景的真实样本重新校准呢？
    droid_calib = rng.uniform(-4.0, 4.0, size=(32, 4)).astype(np.float32)
    d_act1_amax = max(float(np.max(np.abs(s))) for s in droid_calib)
    d_act2_amax = max(float(np.max(np.abs(np.maximum(0.0, s @ W1)))) for s in droid_calib)
    d_act1_scale = calc_scale(d_act1_amax)
    d_act2_scale = calc_scale(d_act2_amax)

    x_d_ok = quantize_int8(x_droid, d_act1_scale)
    h1_d_ok = np.maximum(0.0, (x_d_ok.astype(np.int32) @ W1_int8.astype(np.int32)) * (d_act1_scale * w1_scale))
    y_droid_fixed = (quantize_int8(h1_d_ok, d_act2_scale).astype(np.int32) @ W2_int8.astype(np.int32)) * (d_act2_scale * w2_scale)
    print("\n  ✅ 换成 DROID 自己场景的 32 帧重新校准后：")
    compare_accuracy(y_droid_ref, y_droid_fixed, "✅ 用匹配场景重新校准后的 DROID")

    print("\n" + "=" * 72)
    print("🎉 恭喜！你刚刚亲手走完了和英伟达 openpi_on_thor 底层完全一致的量化全流程！")
    print("   映射回官方代码：")
    print("   • 第 4 步 = deployment_scripts/calibration_data.py")
    print("   • 第 3+5(A) 步 = deployment_scripts/pytorch_to_onnx.py (ModelOpt 插 Q/DQ)")
    print("   • 第 5(B) 步 = deployment_scripts/build_engine.sh (TensorRT 编纯整数/FP8引擎)")
    print("   • 第 6 步 = deployment_scripts/pi05_inference.py (compare 模式算余弦相似度)")
    print("=" * 72)


if __name__ == "__main__":
    main()
