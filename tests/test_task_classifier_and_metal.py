"""Tests for zero-LLM task classifier and Apple Silicon Metal dispatch."""

from __future__ import annotations

from nadia_profiler import AcceleratorInfo, AcceleratorKind, StorageClass, simulate_profile

from nadia_router import classify_prompt_task, plan_dispatch


def test_classify_prompt_task() -> None:
    assert classify_prompt_task("What time is it?").task == "general"
    assert classify_prompt_task("Turn on the living room lights", has_tools=True).task == "general"
    assert classify_prompt_task("Refactor src/server/app.py to fix this bug").task == "coding"
    assert classify_prompt_task("```python\nprint(1)\n```").task == "coding"
    assert classify_prompt_task("Prove this theorem step by step").task == "reasoning"
    assert classify_prompt_task("Describe this photo", has_image=True).task == "vision"


def test_apple_metal_auto_dispatch_vs_linux_igpu() -> None:
    mac = simulate_profile(
        16.0,
        storage=StorageClass.NVME,
        os_name="macos",
        simd_level="neon",
        accelerators=[
            AcceleratorInfo(
                kind=AcceleratorKind.APPLE_METAL,
                name="Apple M3 (10 cores)",
                vendor="apple",
                compute_api="metal",
            )
        ],
    )
    dec_mac = plan_dispatch(mac, backend_name="ik_llama")
    assert dec_mac.offload_policy == "apple_metal_unified"
    assert dec_mac.gpu_layers == 99

    linux_igpu = simulate_profile(
        16.0,
        storage=StorageClass.NVME,
        os_name="linux",
        accelerators=[
            AcceleratorInfo(kind=AcceleratorKind.VULKAN_IGPU, name="Intel Iris", vendor="intel")
        ],
    )
    dec_lin = plan_dispatch(linux_igpu, backend_name="ik_llama")
    assert dec_lin.device == "cpu"
    assert dec_lin.gpu_layers == 0
