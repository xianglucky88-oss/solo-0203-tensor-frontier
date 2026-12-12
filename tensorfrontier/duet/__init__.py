"""Two-party segmented contraction with offline receipt merging.

The split work-order/endpoint/merger model lets two parties contract one
eliminated axis while each only holds its own slice; the merger reconstructs
the full batched result from sealed receipts without ever holding tensors.
"""

from .budget import BudgetMeter, BudgetViolation
from .delivery import deliver, endpoint_inputs
from .endpoint import EndpointRun, InputVersionError, NonFinitePartialError, run_endpoint
from .inbox import Inbox
from .merger import MergeFailure, MergeReport, merge
from .receipt import Receipt
from .workorder import (
    ENDPOINTS,
    WorkOrder,
    build_order,
    slice_operand,
    tensor_version,
)

__all__ = [
    "BudgetMeter",
    "BudgetViolation",
    "EndpointRun",
    "Inbox",
    "InputVersionError",
    "MergeFailure",
    "MergeReport",
    "NonFinitePartialError",
    "Receipt",
    "WorkOrder",
    "ENDPOINTS",
    "build_order",
    "deliver",
    "endpoint_inputs",
    "merge",
    "run_endpoint",
    "slice_operand",
    "tensor_version",
]
