"""Two-stage batched inference engine built on the existing entry points.

Each micro-batch runs stage one (projection) and stage two (score) through
:func:`tensorfrontier.execute.run`, so every binary contraction is still
validated and journaled by the original runtime.  Stage outputs are rendered
through the endpoint storage format and read back before the next stage
consumes them.

A :class:`~tensorfrontier.meter.ByteMeter` per execution scope accounts for
temporary bytes.  At a same-device handoff the producer's saved payloads are
retained until the consumer reads them back, so the saved and readback
buffers genuinely coexist; across devices each saved payload is released as
soon as the readback copy exists.  Original inputs are never claimed as
temporary bytes and are reported separately.
"""

import hashlib
from dataclasses import dataclass, field

from .meter import ByteMeter
from .placement import select_plan
from .runtime import Executable
from .storage import format_width, pack, render_tuple, unpack
from .workorder import stage_geometry, stage_network
from .execute import run as run_network


@dataclass(frozen=True)
class HandoffRecord:
    sample_id: object
    stage_id: str
    output_axes: tuple
    shape: tuple
    saved_values: tuple
    readback_values: tuple
    endpoint_format: str
    payload_bytes: int


@dataclass(frozen=True)
class StageReceipt:
    stage_id: str
    batch_index: int
    sample_ids: tuple
    scope: str
    plan_choice: object
    endpoint_format: str
    handoffs: tuple
    output_axes: tuple
    output_shape: tuple
    outputs: object
    byte_snapshot: object
    internal_slot_peak: int
    input_bytes: int
    checksum: str


@dataclass
class _ScopeLedger:
    meters: dict = field(default_factory=dict)

    def meter(self, scope, budgets):
        if scope not in self.meters:
            self.meters[scope] = ByteMeter(scope, budgets[scope])
        return self.meters[scope]


def _checksum(payload):
    digest = hashlib.sha256()
    digest.update(repr(payload).encode("utf-8"))
    return digest.hexdigest()


def _handoff_network(order, stage, readback):
    """Build the score network with the projection readback as first operand."""
    from .network import compile

    geometry = stage_geometry(order, stage)
    first = geometry.inputs[0]
    replaced = type(first)(first.axes, first.shape, tuple(readback))
    operands = (replaced,) + geometry.inputs[1:]
    return compile(operands, geometry.output)


def _network_for(order, stage, sample_id, readback):
    if readback is None:
        return stage_network(order, stage, sample_id)
    return _handoff_network(order, stage, readback)


def _run_stage(order, stage, batch_index, sample_ids, placement, budgets,
               ledger, input_override, same_scope):
    """Run one stage over one micro-batch and record the handoff endpoint."""
    stage_id = stage.stage_id
    scope = placement.stage_scopes[stage_id]
    endpoint_format = placement.stage_endpoint_formats[stage_id]
    meter = ledger.meter(scope, budgets)
    geometry = stage_geometry(order, stage)
    plan = select_plan(geometry, placement.stage_plans[stage_id])

    handoffs = {}
    outputs = {}
    slot_peak = 0
    retained_saved = []
    for sample_id in sample_ids:
        tag = f"b{batch_index}:{stage_id}:{sample_id}"
        readback_input = (
            None if input_override is None else input_override[sample_id]
        )
        network = _network_for(order, stage, sample_id, readback_input)
        # The internal contraction is bounded by its own logical slot peak;
        # the byte budget governs the full scope including handoff buffers.
        executable = Executable(network.binding, plan, plan.peak)
        result = run_network(network, executable)

        live_names = {}
        root_name = None
        for event, mask, slots, _total in result.journal:
            if event == "claim":
                name = f"{tag}:claim:{mask}:{len(live_names)}"
                live_names.setdefault(mask, []).append(name)
                meter.claim(name, slots * 8)
                if mask == network.full:
                    root_name = name
            else:
                meter.release(live_names[mask].pop())
        slot_peak = max(slot_peak, result.temporary_peak)

        saved = render_tuple(result.tensor.values, endpoint_format)
        payload = b"".join(pack(value, endpoint_format) for value in saved)
        width = format_width(endpoint_format)
        saved_name = f"{tag}:handoff-saved"
        readback_name = f"{tag}:handoff-readback"
        meter.claim(saved_name, len(payload))
        meter.claim(readback_name, len(payload))
        readback = tuple(
            unpack(payload[offset:offset + width], endpoint_format)
            for offset in range(0, len(payload), width)
        )
        meter.release(readback_name)
        # The saved payload now represents the root output; drop the internal
        # root so roots never accumulate across samples.
        if root_name is not None:
            meter.release(root_name)
        if same_scope:
            # The consumer on this same scope still needs the saved payload.
            retained_saved.append(saved_name)
        else:
            meter.release(saved_name)

        handoffs[sample_id] = HandoffRecord(
            sample_id,
            stage_id,
            result.tensor.axes,
            result.tensor.shape,
            saved,
            readback,
            endpoint_format,
            len(payload),
        )
        outputs[sample_id] = readback

    for saved_name in retained_saved:
        meter.release(saved_name)

    input_bytes = sum(
        sum(len(values) for values in order.samples[sample_id].values()) * 8
        for sample_id in sample_ids
    )
    snapshot = meter.snapshot()
    output_shape = tuple(geometry.sizes[axis] for axis in stage.output_axes)
    receipt = StageReceipt(
        stage_id,
        batch_index,
        tuple(sample_ids),
        scope,
        placement.stage_plans[stage_id],
        endpoint_format,
        tuple(handoffs[sample_id] for sample_id in sample_ids),
        stage.output_axes,
        output_shape,
        outputs,
        snapshot,
        slot_peak,
        input_bytes,
        _checksum(
            (
                stage_id,
                batch_index,
                tuple(sample_ids),
                tuple(
                    (sample_id, handoffs[sample_id].saved_values)
                    for sample_id in sample_ids
                ),
                snapshot["peak"],
            )
        ),
    )
    return receipt, outputs


def execute_batches(order, placement, budgets, batches):
    """Run every micro-batch for one placement; returns ordered stage receipts."""
    ledger = _ScopeLedger()
    receipts = []
    same_scope = (
        placement.stage_scopes[order.stages[0].stage_id]
        == placement.stage_scopes[order.stages[1].stage_id]
    )
    for batch_index, sample_ids in enumerate(batches):
        projection_receipt, projected = _run_stage(
            order, order.stages[0], batch_index, sample_ids,
            placement, budgets, ledger, None, same_scope,
        )
        scoring_receipt, _ = _run_stage(
            order, order.stages[1], batch_index, sample_ids,
            placement, budgets, ledger, projected, False,
        )
        receipts.append((projection_receipt, scoring_receipt))
    return receipts, ledger
