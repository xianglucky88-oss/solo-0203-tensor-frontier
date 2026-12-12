"""Endpoint-side execution over one owned split-axis segment.

An endpoint receives only:
  * its own slice of every operand mentioning the split axis, and
  * the shared operands the work order allows.

It never sees the other endpoint's inputs.  Contraction proceeds in chunks of
the split axis.  Every chunk partial is summed with :func:`math.fsum`; if a
chunk's exact partial sum leaves the finite range the chunk is bisected and
recomputed as smaller receipts, so every emitted payload stays finite while the
merging party can still recover the grand total (including cancellation that
only appears when the segments meet).

All buffers beyond the endpoint's original inputs go through a
:class:`~tensorfrontier.duet.budget.BudgetMeter`, including the term workspaces,
new accumulators coexisting with previous ones, and receipts waiting in the
outbox.
"""

import math
from dataclasses import dataclass
from itertools import product

from ..coordinates import indices
from .budget import BudgetMeter
from .receipt import Receipt
from .workorder import ENDPOINTS, tensor_version


class InputVersionError(ValueError):
    """The payloads handed to the endpoint do not match the work order hashes."""


class NonFinitePartialError(RuntimeError):
    """A width-one split block still has no finite partial sum."""


@dataclass(frozen=True)
class EndpointRun:
    endpoint: str
    receipts: tuple
    peak_elements: int
    cap: int
    journal: tuple


def _check_versions(order, endpoint, operands):
    expected = order.input_versions[endpoint]
    for i, tensor in enumerate(operands):
        if tensor is None:
            if expected["slice"][i] is not None or expected["shared"][i] is not None:
                raise InputVersionError(f"operand {i} missing on endpoint {endpoint}")
            continue
        actual = tensor_version(tensor)
        want = expected["slice"][i] if i in order.split_operands else expected["shared"][i]
        if actual != want:
            raise InputVersionError(
                f"operand {i} on endpoint {endpoint}: version {actual} != ordered {want}"
            )


def _sizes(order):
    sizes = {}
    for axes, shape in order.operand_geometry:
        for axis, size in zip(axes, shape):
            sizes[axis] = size
    return sizes


def _local_position(tensor, split_axis, seg_lo, coordinate):
    """Index a sliced operand: global split coordinates shift to local ones."""
    flat = 0
    for axis, stride in zip(tensor.axes, tensor.strides):
        idx = coordinate[axis]
        if axis == split_axis:
            idx -= seg_lo
        flat += idx * stride
    return flat


def _chunk_partial(order, operands, sizes, lo, hi, meter, tag_prefix, seg_lo):
    """Contract the split-axis block [lo, hi); claim every extra buffer."""
    output_axes = order.output_axes
    output_size = 1
    for size in order.output_shape:
        output_size *= size
    hidden_axes = tuple(axis for axis in sizes if axis not in output_axes)
    hidden_extents = []
    for axis in hidden_axes:
        hidden_extents.append(range(lo, hi) if axis == order.split_axis else range(sizes[axis]))
    term_count = 1
    for rng in hidden_extents:
        term_count *= len(rng)

    acc_tag = f"{tag_prefix}:accumulator"
    meter.claim(acc_tag, output_size)
    values = [0.0] * output_size

    def terms(lookup):
        for hidden_coord in product(*hidden_extents):
            local = dict(zip(hidden_axes, hidden_coord))
            local.update(lookup)
            yield math.prod(
                tensor.values[
                    _local_position(tensor, order.split_axis, seg_lo, local)
                ]
                for tensor in operands
            )

    for flat, coord in enumerate(indices(sizes, output_axes)):
        lookup = dict(zip(output_axes, coord))
        terms_tag = f"{tag_prefix}:terms:{flat}"
        meter.claim(terms_tag, term_count)
        materialized = [*terms(lookup)]
        try:
            # fsum keeps an internal high-precision running sum; when the
            # exact partial exceeds the finite float range it raises rather
            # than silently emitting infinity.  That is the signal to bisect
            # this block at the caller.
            partial = math.fsum(materialized)
        except OverflowError:
            meter.release(terms_tag)
            meter.release(acc_tag)
            return None
        meter.release(terms_tag)
        values[flat] = partial

    if not all(math.isfinite(v) for v in values):
        meter.release(acc_tag)
        return None
    return acc_tag, values, output_size, term_count


def run_endpoint(order, endpoint, operands, *, initial_chunk=None):
    """Produce sealed receipts covering this endpoint's ordered segment."""
    if endpoint not in ENDPOINTS:
        raise ValueError("unknown endpoint")
    _check_versions(order, endpoint, operands)

    cap = order.budget_caps[endpoint]
    meter = BudgetMeter(cap)
    sizes = _sizes(order)
    seg_lo, seg_hi = order.segments[endpoint]
    if initial_chunk is None:
        initial_chunk = seg_hi - seg_lo

    receipts = []
    outbox = []  # generated but not yet handed off; counted on the meter

    def emit(lo, hi, values, output_size, acc_tag):
        index = len(receipts)
        outbox_tag = f"outbox:{index}"
        # The finished receipt payload is a new buffer coexisting with the
        # accumulator until the accumulator is released.
        meter.claim(outbox_tag, output_size)
        meter.release(acc_tag)
        expected = order.input_versions[endpoint]
        receipt = Receipt(
            order_id=order.order_id,
            sample_id=order.sample_id,
            endpoint=endpoint,
            coverage=(lo, hi),
            split_axis=order.split_axis,
            output_axes=order.output_axes,
            output_shape=order.output_shape,
            slice_versions=expected["slice"],
            shared_versions=expected["shared"],
            values=tuple(values),
            peak_elements=meter.peak,
            cap=cap,
            receipt_index=index,
        ).with_seal()
        receipts.append(receipt)
        outbox.append((outbox_tag, receipt))

    def process(lo, hi, depth):
        # Top level walks the segment in the configured chunk size; deeper
        # levels always handle the whole bisected block in one attempt.
        width = hi - lo
        chunk = min(width, initial_chunk) if depth == 0 else width
        cursor = lo
        while cursor < hi:
            block_hi = min(cursor + chunk, hi)
            tag = f"d{depth}:{cursor}:{block_hi}"
            outcome = _chunk_partial(
                order, operands, sizes, cursor, block_hi, meter, tag, seg_lo
            )
            if outcome is None:
                # Exact block partial sum overflows: bisect and retry so each
                # emitted receipt stays finite.
                if block_hi - cursor == 1:
                    raise NonFinitePartialError(
                        f"split index {cursor} has no finite partial sum"
                    )
                mid = cursor + (block_hi - cursor) // 2
                process(cursor, mid, depth + 1)
                process(mid, block_hi, depth + 1)
            else:
                acc_tag, values, output_size, _ = outcome
                emit(cursor, block_hi, values, output_size, acc_tag)
            cursor = block_hi

    process(seg_lo, seg_hi, 0)

    # Handoff: outbox entries leave the endpoint together; until this point
    # every generated partial result has been counted as held.
    sealed = []
    for tag, receipt in outbox:
        meter.release(tag)
        sealed.append(receipt)
    assert meter.occupied == 0
    return EndpointRun(endpoint, tuple(sealed), meter.peak, cap, tuple(meter.journal))
