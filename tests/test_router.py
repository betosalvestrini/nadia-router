"""Unit tests for nadia-router."""

from __future__ import annotations

from nadia_profiler import AcceleratorInfo, AcceleratorKind, simulate_profile

from nadia_router import build_capability_matrix, plan_dispatch


def test_capability_matrix_and_no_fake_npu() -> None:
    profile = simulate_profile(
        ram_gb=16,
        accelerators=[AcceleratorInfo(kind=AcceleratorKind.OPENVINO_NPU, name="Intel NPU")],
    )
    devices = {c.device for c in build_capability_matrix(profile)}
    assert {"cpu", "npu"}.issubset(devices)

    # ik_llama has no NPU execution path -> must fall back honestly to cpu with gpu_layers=0.
    decision = plan_dispatch(profile, backend_name="ik_llama", requested_offload="npu")
    assert decision.device == "cpu"
    assert decision.gpu_layers == 0
    assert decision.warnings

    # qnn routes directly to the detected NPU in auto and npu modes.
    qnn_dec = plan_dispatch(profile, backend_name="qnn", requested_offload="auto")
    assert qnn_dec.device == "npu"
    assert qnn_dec.prefill_device == "npu"
    assert qnn_dec.decode_device == "npu"


def test_dgpu_and_explicit_igpu_offload() -> None:
    p_dgpu = simulate_profile(
        ram_gb=16,
        accelerators=[AcceleratorInfo(kind=AcceleratorKind.DISCRETE_GPU, name="RTX 4060")],
    )
    d = plan_dispatch(p_dgpu, backend_name="ik_llama", requested_offload="auto")
    assert d.device == "dgpu"
    assert d.gpu_layers == 99

    p_igpu = simulate_profile(
        ram_gb=16,
        accelerators=[AcceleratorInfo(kind=AcceleratorKind.VULKAN_IGPU, name="Iris Xe")],
    )
    d_auto = plan_dispatch(p_igpu, backend_name="ik_llama", requested_offload="auto")
    assert d_auto.device == "cpu"
    d_exp = plan_dispatch(p_igpu, backend_name="ik_llama", requested_offload="igpu")
    assert d_exp.device == "igpu"
    assert d_exp.gpu_layers == 99


def test_custom_backend_capability_flags() -> None:
    p_dgpu = simulate_profile(
        ram_gb=16,
        accelerators=[AcceleratorInfo(kind=AcceleratorKind.DISCRETE_GPU, name="RTX 4060")],
    )
    d_gpu = plan_dispatch(p_dgpu, backend_name="ollama", supports_gpu=True)
    assert d_gpu.device == "dgpu"
    assert d_gpu.gpu_layers == 99

    p_npu = simulate_profile(
        ram_gb=16,
        accelerators=[AcceleratorInfo(kind=AcceleratorKind.SNAPDRAGON_NPU, name="Hexagon NPU")],
    )
    d_npu = plan_dispatch(p_npu, backend_name="custom-npu", supports_npu=True)
    assert d_npu.device == "npu"
    assert d_npu.prefill_device == "npu"
    assert d_npu.decode_device == "npu"

    d_no_npu = plan_dispatch(
        p_npu, backend_name="custom-cpu", supports_npu=False, requested_offload="npu"
    )
    assert d_no_npu.device == "cpu"
    assert d_no_npu.warnings


def test_mixed_offload_and_custom_gpu_layers() -> None:
    p_igpu = simulate_profile(
        ram_gb=16,
        accelerators=[AcceleratorInfo(kind=AcceleratorKind.VULKAN_IGPU, name="Adreno X1-45")],
    )
    d_mix = plan_dispatch(
        p_igpu, backend_name="ik_llama", requested_offload="mixed", gpu_layers=12
    )
    assert d_mix.device == "mixed"
    assert d_mix.prefill_device == "igpu"
    assert d_mix.decode_device == "mixed"
    assert d_mix.gpu_layers == 12

    d_exp = plan_dispatch(
        p_igpu, backend_name="ik_llama", requested_offload="igpu", gpu_layers=20
    )
    assert d_exp.device == "igpu"
    assert d_exp.gpu_layers == 20

    p_cpu = simulate_profile(ram_gb=16)
    d_fb = plan_dispatch(p_cpu, backend_name="ik_llama", requested_offload="mixed")
    assert d_fb.device == "cpu"
    assert d_fb.gpu_layers == 0
    assert d_fb.warnings


def test_moe_hybrid_dispatch_policy() -> None:
    p_igpu = simulate_profile(
        ram_gb=16,
        accelerators=[AcceleratorInfo(kind=AcceleratorKind.VULKAN_IGPU, name="Adreno X1-45")],
    )
    d = plan_dispatch(
        p_igpu,
        backend_name="ik_llama",
        is_moe=True,
        requested_offload="moe-hybrid",
    )
    assert d.device == "mixed"
    assert d.prefill_device == "igpu"
    assert d.decode_device == "cpu"
    assert d.gpu_layers == 99
    assert d.moe_expert_placement == "hybrid"
    assert d.offload_policy == "moe_igpu_attention_cpu_experts"


def test_amd_xdna1_fallback_and_xdna2_flm_routing() -> None:
    p_xdna1 = simulate_profile(
        ram_gb=16,
        accelerators=[
            AcceleratorInfo(
                kind=AcceleratorKind.AMD_XDNA_NPU,
                name="AMD XDNA 1 NPU (Phoenix/Hawk Point) [1022:1502] (/dev/accel/accel0)",
                vendor="amd",
                compute_api="xdna1",
                supports_prefill_offload=False,
            )
        ],
    )
    d1_npu = plan_dispatch(p_xdna1, backend_name="ik_llama", requested_offload="npu")
    assert d1_npu.device == "cpu"
    assert d1_npu.offload_policy == "cpu_only"
    assert any("XDNA 1" in w for w in d1_npu.warnings)

    d1_flm = plan_dispatch(p_xdna1, backend_name="flm", requested_offload="auto")
    assert d1_flm.device == "cpu"
    assert d1_flm.offload_policy == "cpu_only"
    assert any("XDNA 1" in w for w in d1_flm.warnings)

    p_xdna2 = simulate_profile(
        ram_gb=32,
        accelerators=[
            AcceleratorInfo(
                kind=AcceleratorKind.AMD_XDNA_NPU,
                name="AMD XDNA 2 NPU (Strix/Krackan/Halo) [1022:17f0] (/dev/accel/accel0)",
                vendor="amd",
                compute_api="xdna2",
                supports_prefill_offload=True,
            )
        ],
    )
    d2_flm = plan_dispatch(p_xdna2, backend_name="flm", requested_offload="auto")
    assert d2_flm.device == "npu"
    assert d2_flm.prefill_device == "npu"
    assert d2_flm.decode_device == "npu"
    assert d2_flm.offload_policy == "npu_xdna2"

    d2_req = plan_dispatch(p_xdna2, backend_name="flm", requested_offload="npu")
    assert d2_req.device == "npu"
    assert d2_req.offload_policy == "npu_xdna2"
