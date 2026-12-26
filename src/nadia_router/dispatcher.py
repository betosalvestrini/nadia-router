"""Capability-aware workload dispatcher."""

from __future__ import annotations

from nadia_profiler.models import AcceleratorKind, HardwareProfile

from nadia_router.models import DeviceCapability, DispatchDecision

_GPU_LAYER_BACKENDS = {"ik_llama", "llama_cpp", "llama.cpp"}
_NPU_BACKENDS = {"openvino", "torc", "qnn", "onnxruntime-qnn"}


def build_capability_matrix(profile: HardwareProfile) -> list[DeviceCapability]:
    """Build a normalized capability list from a HardwareProfile."""
    caps = [
        DeviceCapability(
            device="cpu",
            name=profile.cpu_model,
            shared_system_ram=True,
            supports_gguf_gpu_layers=False,
            supports_npu_prefill=False,
        )
    ]
    for acc in profile.accelerators:
        if acc.kind == AcceleratorKind.DISCRETE_GPU:
            caps.append(
                DeviceCapability(
                    device="dgpu",
                    name=acc.name,
                    shared_system_ram=False,
                    supports_gguf_gpu_layers=True,
                )
            )
        elif acc.kind in {AcceleratorKind.VULKAN_IGPU, AcceleratorKind.INTEL_SYCL}:
            caps.append(
                DeviceCapability(
                    device="igpu",
                    name=acc.name,
                    shared_system_ram=True,
                    supports_gguf_gpu_layers=True,
                )
            )
        elif acc.kind in {AcceleratorKind.OPENVINO_NPU, AcceleratorKind.SNAPDRAGON_NPU}:
            caps.append(
                DeviceCapability(
                    device="npu",
                    name=acc.name,
                    shared_system_ram=True,
                    supports_npu_prefill=True,
                )
            )
    return caps


def plan_dispatch(
    profile: HardwareProfile,
    backend_name: str,
    is_ternary: bool = False,
    is_moe: bool = False,
    requested_offload: str = "auto",
    supports_gpu: bool | None = None,
    supports_npu: bool | None = None,
    gpu_layers: int | None = None,
) -> DispatchDecision:
    """Choose an honest device placement supported by both host and backend."""
    backend = backend_name.strip().lower()
    req = requested_offload.strip().lower()
    caps = build_capability_matrix(profile)
    warnings: list[str] = []

    has_dgpu = any(c.device == "dgpu" for c in caps)
    has_igpu = any(c.device == "igpu" for c in caps)
    has_npu = any(c.device == "npu" for c in caps)
    backend_has_gpu = (
        supports_gpu if supports_gpu is not None else (backend in _GPU_LAYER_BACKENDS)
    )
    backend_has_npu = (
        supports_npu if supports_npu is not None else (backend in _NPU_BACKENDS)
    )

    if req == "cpu" or is_ternary:
        reason = (
            "Ternary kernels execute on CPU SIMD."
            if is_ternary
            else "CPU execution explicitly requested."
        )
        return DispatchDecision(device="cpu", reason=reason)

    if req == "npu":
        if has_npu and backend_has_npu:
            decode_dev = "npu" if backend in {"qnn", "onnxruntime-qnn"} else "cpu"
            return DispatchDecision(
                device="npu",
                prefill_device="npu",
                decode_device=decode_dev,  # type: ignore[arg-type]
                gpu_layers=0,
                offload_policy="npu_qnn",
                reason=f"Routing inference to NPU via {backend}.",
            )
        warnings.append(
            f"Requested NPU offload, but backend '{backend}' has no NPU execution path; "
            "falling back to CPU."
        )
        return DispatchDecision(
            device="cpu",
            offload_policy="cpu_only",
            reason=f"Backend '{backend}' does not support NPU offload.",
            warnings=warnings,
        )

    if req == "moe-hybrid" or (req == "mixed" and is_moe):
        if (has_dgpu or has_igpu) and backend_has_gpu:
            prefill_dev = "dgpu" if has_dgpu else "igpu"
            layers = gpu_layers if gpu_layers is not None else 99
            policy = (
                "moe_dgpu_attention_cpu_experts"
                if prefill_dev == "dgpu"
                else "moe_igpu_attention_cpu_experts"
            )
            return DispatchDecision(
                device="mixed",
                prefill_device=prefill_dev,  # type: ignore[arg-type]
                decode_device="cpu",
                gpu_layers=max(layers, 1),
                moe_router_device="cpu",
                offload_policy=policy,
                moe_expert_placement="hybrid",
                reason=(
                    f"MoE hybrid offload: attention/prefill on {prefill_dev.upper()} "
                    f"({max(layers, 1)} layers) with CPU/mmap experts via {backend}."
                ),
            )
        warnings.append(
            f"Requested MoE hybrid offload is unavailable for backend '{backend}'; using CPU."
        )
        return DispatchDecision(
            device="cpu",
            offload_policy="cpu_only",
            reason="Fallback to CPU.",
            warnings=warnings,
        )

    if req == "mixed":
        if (has_dgpu or has_igpu) and backend_has_gpu:
            prefill_dev = "dgpu" if has_dgpu else "igpu"
            layers = gpu_layers if gpu_layers is not None else 14
            return DispatchDecision(
                device="mixed",
                prefill_device=prefill_dev,  # type: ignore[arg-type]
                decode_device="mixed",
                gpu_layers=max(layers, 1),
                offload_policy="mixed_split",
                reason=(
                    f"Mixed CPU+{prefill_dev.upper()} split offload ({max(layers, 1)} GPU layers) "
                    f"via {backend}."
                ),
            )
        warnings.append(
            f"Requested mixed offload is unavailable for backend '{backend}'; using CPU."
        )
        return DispatchDecision(
            device="cpu",
            offload_policy="cpu_only",
            reason="Fallback to CPU.",
            warnings=warnings,
        )

    if req in {"dgpu", "igpu"}:
        available = has_dgpu if req == "dgpu" else has_igpu
        if available and backend_has_gpu:
            layers = gpu_layers if gpu_layers is not None else 99
            return DispatchDecision(
                device=req,  # type: ignore[arg-type]
                prefill_device=req,  # type: ignore[arg-type]
                decode_device=req,  # type: ignore[arg-type]
                gpu_layers=layers,
                offload_policy=f"{req}_full",
                moe_expert_placement="gpu" if is_moe else "cpu",
                reason=f"GPU offload enabled for {req} ({layers} layers) via {backend}.",
            )
        warnings.append(
            f"Requested {req} offload is unavailable for backend '{backend}'; using CPU."
        )
        return DispatchDecision(
            device="cpu",
            offload_policy="cpu_only",
            reason="Fallback to CPU.",
            warnings=warnings,
        )

    # Auto mode: route QNN or caller-declared NPU backends straight to a detected NPU.
    if has_npu and (backend in {"qnn", "onnxruntime-qnn"} or supports_npu is True):
        decode_dev = "npu" if backend in {"qnn", "onnxruntime-qnn"} or supports_npu else "cpu"
        return DispatchDecision(
            device="npu",
            prefill_device="npu",
            decode_device=decode_dev,  # type: ignore[arg-type]
            gpu_layers=0,
            offload_policy="npu_qnn",
            reason=f"Routing inference to NPU via {backend}.",
        )

    # Auto mode: only offload to discrete GPU by default; keep shared-RAM iGPU opt-in because
    # iGPU competes with CPU for the same memory bandwidth on 4-16 GB systems.
    if has_dgpu and backend_has_gpu:
        return DispatchDecision(
            device="dgpu",
            prefill_device="dgpu",
            decode_device="dgpu",
            gpu_layers=99,
            offload_policy="dgpu_full",
            moe_expert_placement="gpu" if is_moe else "cpu",
            reason=f"Discrete GPU detected and supported by {backend}.",
        )
    if has_igpu and backend_has_gpu and not is_moe:
        return DispatchDecision(
            device="cpu",
            prefill_device="cpu",
            decode_device="cpu",
            gpu_layers=0,
            reason=(
                "Integrated GPU shares system RAM bandwidth with CPU; defaulting to CPU. "
                "Use --offload igpu to benchmark Vulkan/SYCL explicitly."
            ),
        )
    return DispatchDecision(
        device="cpu",
        reason="CPU execution selected (safe default for backend/hardware combination).",
    )
