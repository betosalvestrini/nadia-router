"""N.A.D.I.A. Layer 2 (Service 2): Execution Scheduler & Chipset Dispatcher."""

from nadia_router.dispatcher import (
    build_capability_matrix,
    classify_prompt_task,
    plan_dispatch,
)
from nadia_router.models import (
    DeviceCapability,
    DispatchDecision,
    TaskKind,
    TaskRouteDecision,
    WorkloadRequest,
)

__version__ = "0.4.0"

__all__ = [
    "DeviceCapability",
    "DispatchDecision",
    "TaskKind",
    "TaskRouteDecision",
    "WorkloadRequest",
    "build_capability_matrix",
    "classify_prompt_task",
    "plan_dispatch",
]
