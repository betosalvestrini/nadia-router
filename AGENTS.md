# AGENTS.md — nadia-router

**Layer 2 (Service 2)** of [N.A.D.I.A.](https://github.com/betosalvestrini/NADIA): capability-aware execution scheduler and honest CPU/iGPU/dGPU/NPU dispatcher.

- **Dependencies**: `pydantic>=2.7`, `nadia-profiler`.
- **Key exports**: `build_capability_matrix`, `plan_dispatch`, `DeviceCapability`, `DispatchDecision`, `WorkloadRequest`.
- **Third-party backends**: Call `plan_dispatch(..., supports_gpu=True|False, supports_npu=True|False)` to route arbitrary runtimes (e.g. Ollama, custom NPU engines) without modifying internal backend sets.

## Commands
```bash
pip install -e ".[dev]"
ruff check src tests
pytest -v
```

## Invariants
- Never claim NPU or GPU offload when either the host hardware OR the backend runtime lacks support; emit a warning and fall back to `cpu` with `gpu_layers=0`.
- Default shared-RAM integrated GPUs to `cpu` in `auto` mode because iGPU and CPU compete for system memory bandwidth on 4–16 GB systems.
- Use `requested_offload="mixed"` with optional `gpu_layers=N` (default `14`) to split layers across CPU + iGPU/dGPU cleanly.
