"""End-to-end delivery helpers for driving both endpoints from a full plan.

The helpers mirror a real deployment: the planning side holds full tensors
long enough to cut them, then hands each endpoint only its authorized inputs.
The merging side in :mod:`tensorfrontier.duet.merger` never receives tensors.
"""

from .endpoint import run_endpoint
from .workorder import ENDPOINTS, slice_operand


def endpoint_inputs(order, full_operands, endpoint):
    """Cut full operands down to what one endpoint is allowed to hold."""
    lo, hi = order.segments[endpoint]
    handed = []
    for i, tensor in enumerate(full_operands):
        if i in order.split_operands:
            handed.append(slice_operand(tensor, order.split_axis, lo, hi))
        else:
            handed.append(tensor)
    return tuple(handed)


def deliver(order, full_operands, *, initial_chunk=None, chunks=None):
    """Run both endpoints and return their :class:`EndpointRun` results."""
    runs = {}
    for endpoint in ENDPOINTS:
        chunk = initial_chunk
        if chunks is not None:
            chunk = chunks[endpoint]
        runs[endpoint] = run_endpoint(
            order,
            endpoint,
            endpoint_inputs(order, full_operands, endpoint),
            initial_chunk=chunk,
        )
    return runs
