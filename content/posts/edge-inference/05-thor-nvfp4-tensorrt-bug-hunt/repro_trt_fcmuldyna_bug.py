#!/usr/bin/env python3
"""Minimal standalone reproducer for TensorRT 10.16 Myelin __myl_FcMulDyna cache hash collision.

Requirements:
    - Blackwell GPU with native FP4 support (e.g., NVIDIA Jetson Thor or RTX 50 series)
    - TensorRT 10.16.1.11 (or target version under test), onnx, numpy, torch
    - No external model weights or datasets required (~1 minute total runtime).

See: https://github.com/NVIDIA/TensorRT/issues/5012
"""
import json
import numpy as np
import onnx
from onnx import helper, TensorProto, numpy_helper
import tensorrt as trt
import torch


def pack_fp4_e2m1(vals_f32: np.ndarray):
    N, K = vals_f32.shape
    lut = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=np.float32)
    s_global = np.float32(max(np.max(np.abs(vals_f32)) / 6.0, 1e-6))
    scaled = np.clip(vals_f32 / s_global, -6.0, 6.0)
    sign = (scaled < 0).astype(np.uint8)
    idx = np.argmin(np.abs(np.abs(scaled)[..., None] - lut[None, None, :]), axis=-1).astype(np.uint8)
    nibbles = (sign << 3) | idx
    packed = (nibbles[:, 0::2] | (nibbles[:, 1::2] << 4)).astype(np.uint8)
    f8_scales = np.full((N, K // 16), 0x38, dtype=np.uint8)  # 1.0 in FP8 E4M3FN
    deq = (np.where(sign == 1, -1.0, 1.0) * lut[idx]).astype(np.float32) * s_global
    return packed, f8_scales, np.array([s_global], dtype=np.float32), deq


def add_fp4_weight(prefix, W_f32, extra_scale=1.0):
    N, K = W_f32.shape
    packed, f8_scales, s_glob, W_deq = pack_fp4_e2m1(W_f32)
    s_glob_scaled = (s_glob * np.float32(extra_scale)).astype(np.float32)
    inits = [
        helper.make_tensor(f"{prefix}_w_f4", TensorProto.FLOAT4E2M1, [N, K], packed.tobytes(), raw=True),
        helper.make_tensor(f"{prefix}_w_s8", TensorProto.FLOAT8E4M3FN, [N, K // 16], f8_scales.tobytes(), raw=True),
        helper.make_tensor(f"{prefix}_w_s32", TensorProto.FLOAT, [1], s_glob_scaled.tobytes(), raw=True),
    ]
    nodes = [
        helper.make_node("DequantizeLinear", [f"{prefix}_w_s8", f"{prefix}_w_s32"], [f"{prefix}_w_sf32"]),
        helper.make_node("DequantizeLinear", [f"{prefix}_w_f4", f"{prefix}_w_sf32"], [f"{prefix}_w_dq"], axis=-1, block_size=16),
        helper.make_node("Transpose", [f"{prefix}_w_dq"], [f"{prefix}_w_t"], perm=[1, 0]),
        helper.make_node("Cast", [f"{prefix}_w_t"], [f"{prefix}_w_f16"], to=TensorProto.FLOAT16),
    ]
    return inits, nodes, f"{prefix}_w_f16", W_deq * float(extra_scale)


def add_fp4_dynq(prefix, x_name, s_global):
    c0 = helper.make_node("Constant", [], [f"{prefix}_c0"], value=numpy_helper.from_array(np.array(s_global, dtype=np.float32)))
    c1 = helper.make_node("Constant", [], [f"{prefix}_c1"], value=numpy_helper.from_array(np.array(s_global, dtype=np.float32)))
    dynq = helper.make_node(
        "TRT_FP4DynamicQuantize",
        [x_name, f"{prefix}_c0"],
        [f"{prefix}_q", f"{prefix}_qs"],
        domain="trt",
        axis=-1,
        block_size=16,
        scale_type=TensorProto.FLOAT8E4M3FN,
    )
    dqs = helper.make_node("DequantizeLinear", [f"{prefix}_qs", f"{prefix}_c1"], [f"{prefix}_ds"])
    dqx = helper.make_node("DequantizeLinear", [f"{prefix}_q", f"{prefix}_ds"], [f"{prefix}_dx"], axis=-1, block_size=16)
    cast = helper.make_node("Cast", [f"{prefix}_dx"], [f"{prefix}_f16"], to=TensorProto.FLOAT16)
    return [c0, dynq, c1, dqs, dqx, cast], f"{prefix}_f16"


def build_two_branch_model(M=976, K=2048, N=16384, s_globals=(0.05, 2.50), up_scales=(1.0, 1.0)):
    rng = np.random.RandomState(42)
    W_up = (rng.randn(N, K) * 0.02).astype(np.float32)
    W_dn = (rng.randn(K, N) * 0.02).astype(np.float32)
    inputs, outputs, inits, nodes, ref_w = [], [], [], [], []
    for bi, sg in enumerate(s_globals):
        inputs += [
            helper.make_tensor_value_info(f"x{bi}", TensorProto.FLOAT16, [1, M, K]),
            helper.make_tensor_value_info(f"g{bi}", TensorProto.FLOAT16, [1, M, N]),
        ]
        outputs.append(helper.make_tensor_value_info(f"y{bi}", TensorProto.FLOAT16, [1, M, K]))
        nq, xu = add_fp4_dynq(f"b{bi}_up_in", f"x{bi}", 0.01)
        iw, nw, wu, W_up_q = add_fp4_weight(f"b{bi}_up_w", W_up, extra_scale=up_scales[bi])
        nodes += nq + nw
        inits += iw
        nodes.append(helper.make_node("MatMul", [xu, wu], [f"b{bi}_up_out"]))
        nodes.append(helper.make_node("Mul", [f"g{bi}", f"b{bi}_up_out"], [f"b{bi}_mul"]))

        nq2, xd = add_fp4_dynq(f"b{bi}_dn_in", f"b{bi}_mul", sg)
        iw2, nw2, wd, W_dn_q = add_fp4_weight(f"b{bi}_dn_w", W_dn, extra_scale=1.0)
        nodes += nq2 + nw2
        inits += iw2
        nodes.append(helper.make_node("MatMul", [xd, wd], [f"y{bi}"]))
        ref_w.append((W_up_q, W_dn_q))
    graph = helper.make_graph(nodes, "fcmuldyna_hash_collision_repro", inputs, outputs, initializer=inits)
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", 20), helper.make_opsetid("trt", 1)], ir_version=10), ref_w


def run_case(label, s_globals, up_scales, mark_debug=False):
    M, K, N = 976, 2048, 16384
    model, ref_w = build_two_branch_model(M, K, N, s_globals=s_globals, up_scales=up_scales)
    logger = trt.Logger(trt.Logger.ERROR)
    builder = trt.Builder(logger)
    net = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    parser = trt.OnnxParser(net, logger)
    assert parser.parse(model.SerializeToString()), [parser.get_error(i) for i in range(parser.num_errors)]
    if mark_debug:
        for i in range(net.num_layers):
            layer = net.get_layer(i)
            for j in range(layer.num_outputs):
                t = layer.get_output(j)
                if t.name in ("b0_mul", "b1_mul"):
                    net.mark_debug(t)
    cfg = builder.create_builder_config()
    cfg.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
    plan = builder.build_serialized_network(net, cfg)
    eng = trt.Runtime(logger).deserialize_cuda_engine(plan)
    info = json.loads(eng.create_engine_inspector().get_engine_information(trt.LayerInformationFormat.JSON))
    fcmul = [(l["Name"], l.get("TacticName", "")) for l in info["Layers"] if "FcMulDyna" in l.get("TacticName", "")]

    ctx = eng.create_execution_context()
    rng = np.random.RandomState(123)
    tensors, refs = {}, []
    for bi, g_scale in enumerate((10.0, 500.0)):
        x = rng.randn(1, M, K).astype(np.float16)
        g = (rng.randn(1, M, N) * g_scale).astype(np.float16)
        tensors[f"x{bi}"] = torch.from_numpy(x).cuda()
        tensors[f"g{bi}"] = torch.from_numpy(g).cuda()
        tensors[f"y{bi}"] = torch.empty((1, M, K), dtype=torch.float16, device="cuda")
        W_up, W_dn = ref_w[bi]
        refs.append(((x.astype(np.float32) @ W_up.T) * g.astype(np.float32)) @ W_dn.T)
    for k, v in tensors.items():
        ctx.set_tensor_address(k, v.data_ptr())
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        assert ctx.execute_async_v3(stream.cuda_stream)
    stream.synchronize()

    print(f"\n[{label}] FcMulDyna count={len(fcmul)}")
    for name, tactic in fcmul:
        print(f"  {name}: {tactic}")
    for bi in range(2):
        out = tensors[f"y{bi}"].cpu().numpy().astype(np.float32)
        ref = refs[bi]
        nr = float(np.linalg.norm(out) / (np.linalg.norm(ref) + 1e-8))
        cos = float(np.dot(out.ravel(), ref.ravel()) / (np.linalg.norm(out) * np.linalg.norm(ref) + 1e-8))
        print(f"  branch_{bi} (up_scale={up_scales[bi]:.2f}, s_dyna={s_globals[bi]:.2f}): norm_ratio={nr:.4f}, cos={cos:.6f}")


if __name__ == "__main__":
    print(f"GPU: {torch.cuda.get_device_name(0)} | CUDA: {torch.version.cuda} | TensorRT: {trt.__version__}")
    run_case("1_BUG_DIFF_S_DYNA", s_globals=(0.05, 2.50), up_scales=(1.0, 1.0), mark_debug=False)
    run_case("2_BUG_DIFF_ALPHA_FC", s_globals=(0.10, 0.10), up_scales=(2.0, 0.04), mark_debug=False)
    run_case("3_CONTROL_EQUAL_RATIO", s_globals=(0.05, 2.50), up_scales=(0.05, 2.50), mark_debug=False)
    run_case("4_WORKAROUND_MARK_DEBUG", s_globals=(0.05, 2.50), up_scales=(1.0, 1.0), mark_debug=True)
