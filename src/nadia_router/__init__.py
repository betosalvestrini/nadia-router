"""N.A.D.I.A. Layer 2 (Service 2): Execution Scheduler & Chipset Dispatcher."""

from nadia_router.dispatcher import build_capability_matrix, plan_dispatch
from nadia_router.models import DeviceCapability, DispatchDecision, WorkloadRequest

__version__ = "0.1.0"

__all__ = [
    "DeviceCapability",
    "DispatchDecision",
    "WorkloadRequest",
    "build_capability_matrix",
    "plan_dispatch",
]
