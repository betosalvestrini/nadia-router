<p align="center">
  <img src="assets/logo.jpg" alt="nadia-router Pixel-Art Shiba Inu Logo" width="180" />
</p>

# nadia-router

**N.A.D.I.A. Layer 2 (Service 2) — Execution Scheduler & Chipset Dispatcher**

Capability-negotiated routing across CPU, iGPU, dGPU, and NPU backends. **Never lies about accelerator offload**: if either the host hardware or the selected runtime lacks a matching execution path, `nadia-router` falls back honestly to `cpu` with `gpu_layers=0` and attaches a clear warning.

Part of the [N.A.D.I.A.](https://github.com/betosalvestrini/NADIA) ecosystem — embed it in any Python LLM launcher or agent router.

## Why Use It Standalone?
- Only depends on `pydantic>=2.7` and `nadia-profiler`.
- Works out of the box with built-in names (`ik_llama`, `llama.cpp`, `qnn`, `onnxruntime-qnn`, `openvino`, `torc`) **and arbitrary third-party runtimes** via `supports_gpu=` and `supports_npu=`.
- Protects 4–16 GB systems from silent slowdowns by defaulting shared-RAM integrated GPUs to `cpu` in `auto` mode (opt-in via `requested_offload="igpu"`).

## Install

```bash
pip install git+https://github.com/betosalvestrini/nadia-router.git
# Or for local development:
pip install -e ".[dev]"
```

## Quickstart (Embed in Your Own Project)

```python
from nadia_profiler import AcceleratorInfo, AcceleratorKind, simulate_profile
from nadia_router import build_capability_matrix, plan_dispatch

profile = simulate_profile(
    ram_gb=16,
    accelerators=[
        AcceleratorInfo(kind=AcceleratorKind.SNAPDRAGON_NPU, name="Qualcomm Hexagon NPU"),
    ],
)

# Inspect normalized device capabilities
for cap in build_capability_matrix(profile):
    print(cap.device, cap.name, cap.supports_npu_prefill)

# Built-in NPU backend -> routes straight to NPU
qnn_decision = plan_dispatch(profile, backend_name="qnn", requested_offload="auto")
print(qnn_decision.device, qnn_decision.reason)

# Backend without NPU path -> honest fallback with warning
cpu_fallback = plan_dispatch(profile, backend_name="ik_llama", requested_offload="npu")
print(cpu_fallback.device, cpu_fallback.warnings)

# Custom third-party backend (e.g., Ollama or a private NPU runtime)
custom = plan_dispatch(profile, backend_name="my-npu-engine", supports_npu=True)
print(custom.device, custom.prefill_device, custom.decode_device)
```

## Key Public API

| Symbol | Purpose |
| :--- | :--- |
| `build_capability_matrix(profile)` | Normalize host CPU/dGPU/iGPU/NPU into `list[DeviceCapability]` |
| `plan_dispatch(profile, backend_name, ...)` | Return honest `DispatchDecision` (`supports_gpu` / `supports_npu` optional overrides) |
| `DeviceCapability` | Normalized capability model |
| `DispatchDecision` | Placement (`device`, `prefill_device`, `decode_device`, `gpu_layers`, `reason`, `warnings`) |
| `WorkloadRequest` | Structured workload description contract |

## Ecosystem

| Layer | Repository | Role |
| :--- | :--- | :--- |
| Layer 1 | [nadia-profiler](https://github.com/betosalvestrini/nadia-profiler) | Hardware probe & memory governor |
| Layer 2 | **nadia-router** (this repo) | CPU/GPU/NPU execution dispatcher |
| Layer 3 | [nadia-compute](https://github.com/betosalvestrini/nadia-compute) | Backend adapters & prebuilt installer |
| Layer 4 | [nadia-memory](https://github.com/betosalvestrini/nadia-memory) | `mmap`/`mlock`/MoE residency & reservations |
| Layer 5 | [nadia-vision](https://github.com/betosalvestrini/nadia-vision) | Zero-residency optical OCR recall |
| Layer 6 | [nadia-voice](https://github.com/betosalvestrini/nadia-voice) | On-demand VAD/STT/TTS voice contracts |
| Orchestrator | [NADIA](https://github.com/betosalvestrini/NADIA) | CLI, catalogs, web search, gateway |

## Test

```bash
ruff check src tests
pytest -v
```

## License

MIT — see [LICENSE](LICENSE).
