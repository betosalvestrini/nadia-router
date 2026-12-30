"""Typed models for capability negotiation and execution placement."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

TargetDevice = Literal["cpu", "igpu", "dgpu", "npu", "mixed"]
TaskKind = Literal["general", "coding", "reasoning", "vision"]


class TaskRouteDecision(BaseModel):
    """Lightweight deterministic task classification for multi-model routing."""

    task: TaskKind
    confidence: float = Field(ge=0.0, le=1.0)
    reason: str


class DeviceCapability(BaseModel):
    """Normalized capability entry for one host compute block."""

    device: TargetDevice
    name: str
    shared_system_ram: bool = True
    supports_gguf_gpu_layers: bool = False
    supports_npu_prefill: bool = False


class WorkloadRequest(BaseModel):
    """Minimal workload description passed to the scheduler."""

    backend_name: str
    is_ternary: bool = False
    is_moe: bool = False
    requested_offload: Literal["auto", "cpu", "igpu", "dgpu", "npu", "mixed", "moe-hybrid"] = "auto"


class DispatchDecision(BaseModel):
    """Honest execution placement decision emitted by nadia-router."""

    device: TargetDevice = "cpu"
    prefill_device: TargetDevice = "cpu"
    decode_device: TargetDevice = "cpu"
    gpu_layers: int = Field(default=0, ge=0)
    moe_router_device: TargetDevice = "cpu"
    offload_policy: str = "cpu_only"
    moe_expert_placement: Literal["cpu", "gpu", "hybrid"] = "cpu"
    reason: str
    warnings: list[str] = Field(default_factory=list)
