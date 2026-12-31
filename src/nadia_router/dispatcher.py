"""Capability-aware workload dispatcher."""

from __future__ import annotations

import re

from nadia_profiler.models import AcceleratorKind, HardwareProfile

from nadia_router.models import (
    DeviceCapability,
    DispatchDecision,
    TaskKind,
    TaskRouteDecision,
)

_GPU_LAYER_BACKENDS = {"ik_llama", "llama_cpp", "llama.cpp"}
_NPU_BACKENDS = {"openvino", "torc", "qnn", "onnxruntime-qnn", "flm", "fastflowlm", "lemonade"}
_XDNA_BACKENDS = {"flm", "fastflowlm", "lemonade"}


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
        elif acc.kind in {
            AcceleratorKind.VULKAN_IGPU,
            AcceleratorKind.INTEL_SYCL,
            AcceleratorKind.APPLE_METAL,
        }:
            caps.append(
                DeviceCapability(
                    device="igpu",
                    name=acc.name,
                    shared_system_ram=True,
                    supports_gguf_gpu_layers=True,
                )
            )
        elif acc.kind == AcceleratorKind.AMD_XDNA_NPU:
            caps.append(
                DeviceCapability(
                    device="npu",
                    name=acc.name,
                    shared_system_ram=True,
                    supports_npu_prefill=acc.supports_prefill_offload,
                )
            )
        elif acc.kind in {
            AcceleratorKind.OPENVINO_NPU,
            AcceleratorKind.SNAPDRAGON_NPU,
            AcceleratorKind.APPLE_ANE,
        }:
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
    has_usable_npu = any(c.device == "npu" and c.supports_npu_prefill for c in caps)
    has_xdna1_only = (
        any(
            a.kind == AcceleratorKind.AMD_XDNA_NPU and a.compute_api == "xdna1"
            for a in profile.accelerators
        )
        and not has_usable_npu
    )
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
        if has_xdna1_only:
            warnings.append(
                "AMD XDNA 1 NPU (Phoenix/Hawk Point) is not supported by Linux "
                "FastFlowLM/Lemonade LLM runtimes (requires XDNA 2); falling back to CPU."
            )
            return DispatchDecision(
                device="cpu",
                offload_policy="cpu_only",
                reason="AMD XDNA 1 NPU is unsupported for Linux LLM offload.",
                warnings=warnings,
            )
        if has_usable_npu and backend_has_npu:
            if backend in _XDNA_BACKENDS:
                return DispatchDecision(
                    device="npu",
                    prefill_device="npu",
                    decode_device="npu",
                    gpu_layers=0,
                    offload_policy="npu_xdna2",
                    reason=f"Routing inference to AMD XDNA 2 NPU via {backend}.",
                )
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

    # Auto mode: route QNN, XDNA 2 (flm/lemonade), or caller-declared NPU backends to usable NPU.
    if has_xdna1_only and backend in _XDNA_BACKENDS:
        warnings.append(
            "AMD XDNA 1 NPU (Phoenix/Hawk Point) is not supported by Linux "
            "FastFlowLM/Lemonade LLM runtimes (requires XDNA 2); falling back to CPU."
        )
        return DispatchDecision(
            device="cpu",
            offload_policy="cpu_only",
            reason="AMD XDNA 1 NPU is unsupported for Linux LLM offload.",
            warnings=warnings,
        )
    if has_usable_npu and (
        backend in {"qnn", "onnxruntime-qnn", *_XDNA_BACKENDS} or supports_npu is True
    ):
        if backend in _XDNA_BACKENDS:
            return DispatchDecision(
                device="npu",
                prefill_device="npu",
                decode_device="npu",
                gpu_layers=0,
                offload_policy="npu_xdna2",
                reason=f"Routing inference to AMD XDNA 2 NPU via {backend}.",
            )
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
    has_apple_metal = any(
        acc.kind == AcceleratorKind.APPLE_METAL for acc in profile.accelerators
    )
    if profile.os_name == "macos" and has_apple_metal and backend_has_gpu:
        layers = gpu_layers if gpu_layers is not None else 99
        return DispatchDecision(
            device="igpu",
            prefill_device="igpu",
            decode_device="igpu",
            gpu_layers=layers,
            offload_policy="apple_metal_unified",
            moe_expert_placement="gpu" if is_moe else "cpu",
            reason=f"Apple Silicon Metal unified-memory offload ({layers} layers) via {backend}.",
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


_CODING_RE = re.compile(
    r"(```|traceback|exception:|syntaxerror|typeerror|"
    r"\b(refactor|debug|unit test|pytest|regex|sql query|dockerfile|"
    r"implement (?:a |the )?(?:function|class|method|api)|fix this bug|"
    r"stack ?trace|compile error)\b|"
    r"\b[\w/-]+\.(?:py|js|ts|tsx|rs|go|cpp|c|h|java|sql)\b)",
    flags=re.IGNORECASE,
)
_REASONING_RE = re.compile(
    r"\b(prove|theorem|derive|step[- ]by[- ]step|big[- ]o|time complexity|"
    r"analyze trade[- ]?offs|compare architecture|mathematical proof|"
    r"solve for|probability of|differential equation)\b",
    flags=re.IGNORECASE,
)


def classify_prompt_task(
    text: str,
    *,
    has_tools: bool = False,
    has_image: bool = False,
) -> TaskRouteDecision:
    """Zero-LLM deterministic prompt classifier for multi-model auto-routing."""
    if has_image:
        return TaskRouteDecision(
            task="vision", confidence=0.95, reason="Request includes image input."
        )
    raw = (text or "").strip()
    if not raw:
        return TaskRouteDecision(task="general", confidence=0.5, reason="Empty prompt.")
    # Fast path for short everyday greetings/commands (avoids regex scans).
    if len(raw) <= 24 and "```" not in raw and "." not in raw and "/" not in raw:
        low = raw.lower()
        if not any(
            k in low
            for k in ("debug", "refactor", "regex", "prove", "derive", "theorem", "pytest")
        ):
            return TaskRouteDecision(
                task="general",
                confidence=0.80,
                reason="Short everyday prompt routed to fast general slot.",
            )
    if _CODING_RE.search(raw):
        return TaskRouteDecision(
            task="coding",
            confidence=0.88,
            reason="Detected code block, source path, stack trace, or coding intent.",
        )
    if _REASONING_RE.search(raw):
        return TaskRouteDecision(
            task="reasoning",
            confidence=0.82,
            reason="Detected multi-step math, proof, or deep analysis intent.",
        )
    task: TaskKind = "general"
    reason = (
        "Tool-assisted everyday request routed to fast general slot."
        if has_tools
        else "General chat prompt routed to fast general slot."
    )
    return TaskRouteDecision(task=task, confidence=0.75, reason=reason)
