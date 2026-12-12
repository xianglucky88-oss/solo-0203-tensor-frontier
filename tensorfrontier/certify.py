"""Independent certification of two-stage batched inference placements.

The certifier rebuilds three independent accounts for every receipt:

1. Resource: replay each scope's byte journal and compare the peak with the
   work-order quota, with original inputs listed separately.
2. Numeric: compare the values actually saved and read back at each endpoint
   against the centralized exact contraction of the original inputs.
3. Coverage: every sample identifier appears exactly once on the declared
   output axes, regardless of batching partition or receipt arrival order.

Per-coordinate absolute-error intervals are propagated with rational bounds,
so the earliest stage whose upper bound exceeds its tolerance can be named.
Adjudication only uses valid receipts received before a stop signal; late
receipts cannot change a verdict already issued.
"""

from dataclasses import dataclass
from fractions import Fraction
from itertools import product
from types import SimpleNamespace

from .meter import replay_byte_journal
from .oracle import exact_evaluate, interval_evaluate, widened_interval
from .workorder import stage_geometry, stage_network


@dataclass(frozen=True)
class CoordinateError:
    coordinate: tuple
    expected: float
    actual_saved: float
    actual_readback: float
    actual_error: float
    interval: tuple
    tolerance: float
    within_tolerance: bool


@dataclass(frozen=True)
class StageCertification:
    stage_id: str
    scopes: tuple
    byte_peak: int
    budgets: object
    within_budget: bool
    coordinate_errors: tuple
    within_tolerance: bool
    first_failing_coordinate: object


@dataclass(frozen=True)
class PlacementVerdict:
    placement_id: str
    status: str
    stage_certifications: object
    scope_peaks: object
    input_bytes: int
    sample_ids: tuple
    missing_samples: tuple
    duplicate_samples: tuple
    reasons: tuple


def _coordinate_at(sizes, axes, index):
    for position, coordinate in enumerate(
        product(*(range(sizes[axis]) for axis in axes))
    ):
        if position == index:
            return coordinate
    raise IndexError(index)


def _exact_view(template, values):
    """Namespace shaped like a Tensor but carrying exact Fraction payloads."""
    return SimpleNamespace(
        axes=tuple(template.axes),
        shape=tuple(template.shape),
        values=tuple(values),
    )


def _stage_operands(order, stage, sample_id, projection_readback=None):
    """Return (network, operands) for a sample, substituting the handoff."""
    if projection_readback is None:
        network = stage_network(order, stage, sample_id)
        return network, network.inputs
    geometry = stage_geometry(order, stage)
    first = geometry.inputs[0]
    replaced = type(first)(first.axes, first.shape, tuple(projection_readback))
    from .network import compile

    operands = (replaced,) + geometry.inputs[1:]
    return compile(operands, geometry.output), operands


def _exact_reference(order, stage):
    """Centralized exact contraction over the original precise inputs.

    The score reference composes the exact projection output (not any rounded
    handoff), so both stages share one centralized exact oracle.
    """
    references = {}
    for sample_id in order.sample_ids:
        if stage.stage_id == "projection":
            network = stage_network(order, stage, sample_id)
            operands = network.inputs
            sizes = dict(network.sizes)
        else:
            projection = order.stages[0]
            projection_network = stage_network(order, projection, sample_id)
            exact_z = exact_evaluate(
                dict(projection_network.sizes),
                projection_network.inputs,
                projection.output_axes,
            )
            geometry = stage_geometry(order, stage)
            first = geometry.inputs[0]
            rational_first = _exact_view(first, exact_z)
            operands = (rational_first,) + geometry.inputs[1:]
            sizes = dict(geometry.sizes)
        references[sample_id] = exact_evaluate(
            sizes, operands, stage.output_axes
        )
    return references


def _point_bounds(operands):
    return tuple(
        (
            tuple(Fraction(v) for v in tensor.values),
            tuple(Fraction(v) for v in tensor.values),
        )
        for tensor in operands
    )


def _score_bounds(network, projection_bounds):
    low, high = projection_bounds
    operands = [((low, high))]
    for tensor in network.inputs[1:]:
        exact = tuple(Fraction(v) for v in tensor.values)
        operands.append((exact, exact))
    return tuple(operands)


def validate_receipt(order, receipt):
    """Structural checks for one receipt; invalid receipts are ignored."""
    if not hasattr(receipt, "stage_id"):
        return False
    stage_ids = {stage.stage_id for stage in order.stages}
    if receipt.stage_id not in stage_ids:
        return False
    if len(receipt.sample_ids) != len(set(receipt.sample_ids)):
        return False
    if not set(receipt.sample_ids) <= set(order.sample_ids):
        return False
    if len(receipt.handoffs) != len(receipt.sample_ids):
        return False
    expected_axes = order.stage(receipt.stage_id).output_axes
    return all(tuple(handoff.output_axes) == tuple(expected_axes)
               for handoff in receipt.handoffs)


def _certify_stage(order, stage, receipts, projection_bounds, budgets,
                   projection_readbacks=None):
    handoffs = {}
    journals = {}
    input_bytes = 0
    for receipt in receipts:
        if receipt.stage_id != stage.stage_id or not validate_receipt(order, receipt):
            continue
        journals.setdefault(receipt.scope, []).extend(receipt.byte_snapshot["journal"])
        input_bytes += receipt.input_bytes
        for handoff in receipt.handoffs:
            handoffs[handoff.sample_id] = handoff
    if projection_readbacks is None:
        projection_readbacks = {}

    exact_refs = _exact_reference(order, stage)
    output_bounds = {}
    coordinate_errors = []
    first_failure = None

    for sample_id in order.sample_ids:
        handoff = handoffs.get(sample_id)
        if handoff is None:
            continue
        if stage.stage_id == "score":
            # The score network consumes the projection stage's readback.
            projection_handoff = projection_readbacks.get(sample_id)
            if projection_handoff is None:
                continue
            readback = projection_handoff.readback_values
        else:
            readback = None
        network, operands = _stage_operands(order, stage, sample_id, readback)
        sizes = dict(network.sizes)
        if stage.stage_id == "projection":
            input_bounds = _point_bounds(operands)
        else:
            input_bounds = _score_bounds(network, projection_bounds[sample_id])
        interval_low, interval_high = interval_evaluate(
            sizes, operands, stage.output_axes, input_bounds
        )
        low, high = widened_interval(
            (interval_low, interval_high),
            handoff.saved_values,
            handoff.endpoint_format,
        )
        output_bounds[sample_id] = (low, high)

        for index, (lo, hi, exact_value) in enumerate(
            zip(low, high, exact_refs[sample_id])
        ):
            readback_value = handoff.readback_values[index]
            actual_error = abs(Fraction(readback_value) - exact_value)
            covers = lo <= exact_value <= hi
            upper_excess = max(hi - exact_value, exact_value - lo)
            within = covers and upper_excess <= Fraction(str(stage.tolerance))
            record = CoordinateError(
                _coordinate_at(sizes, stage.output_axes, index),
                float(exact_value),
                handoff.saved_values[index],
                readback_value,
                float(actual_error),
                (float(lo), float(hi)),
                stage.tolerance,
                within,
            )
            coordinate_errors.append((sample_id, record))
            if not within and first_failure is None:
                first_failure = (sample_id, record)

    scope_peaks = {}
    scope_budgets = {}
    within_budget = True
    for scope, rows in journals.items():
        peak, live = replay_byte_journal(rows, budgets[scope])
        if live:
            raise ValueError(f"scope {scope!r} ended with live temporary buffers")
        scope_peaks[scope] = peak
        scope_budgets[scope] = budgets[scope]
        if peak > budgets[scope]:
            within_budget = False

    return StageCertification(
        stage.stage_id,
        tuple(sorted(scope_peaks)),
        max(scope_peaks.values(), default=0),
        scope_budgets,
        within_budget,
        tuple(coordinate_errors),
        all(record.within_tolerance for _, record in coordinate_errors),
        first_failure,
    ), output_bounds, scope_peaks, input_bytes


def certify_placement(order, placement_id, receipts, budgets):
    """Adjudicate one placement from the valid receipts received so far.

    Accepts either a flat sequence of receipts or a sequence of
    ``(projection, score)`` pairs; arrival order is irrelevant.
    """
    flattened = []
    for item in receipts:
        if isinstance(item, (list, tuple)) and item and hasattr(
            item[0], "stage_id"
        ):
            flattened.extend(item)
        else:
            flattened.append(item)
    receipts = [
        receipt for receipt in flattened if validate_receipt(order, receipt)
    ]

    # Coverage is per stage: every sample must appear exactly once in the
    # projection receipts and exactly once in the score receipts.  A sample
    # legitimately appears once per stage.
    duplicates = []
    for stage in order.stages:
        stage_seen = []
        for receipt in receipts:
            if receipt.stage_id != stage.stage_id:
                continue
            for sample_id in receipt.sample_ids:
                if sample_id in stage_seen:
                    duplicates.append(sample_id)
                stage_seen.append(sample_id)
    covered = {
        sample_id
        for stage in order.stages
        for receipt in receipts
        if receipt.stage_id == stage.stage_id
        for sample_id in receipt.sample_ids
    }
    missing = tuple(
        sample_id for sample_id in order.sample_ids if sample_id not in covered
    )

    projection_readbacks = {
        handoff.sample_id: handoff
        for receipt in receipts
        if receipt.stage_id == "projection"
        for handoff in receipt.handoffs
    }
    projection_cert, projection_bounds, projection_scopes, projection_inputs = (
        _certify_stage(order, order.stages[0], receipts, {}, budgets)
    )
    score_cert, _, score_scopes, _ = _certify_stage(
        order, order.stages[1], receipts, projection_bounds, budgets,
        projection_readbacks,
    )

    scope_peaks = {}
    for scopes in (projection_scopes, score_scopes):
        for scope, peak in scopes.items():
            scope_peaks[scope] = max(scope_peaks.get(scope, 0), peak)

    over_quota = (
        not projection_cert.within_budget or not score_cert.within_budget
    )
    over_tolerance = (
        not projection_cert.within_tolerance
        or not score_cert.within_tolerance
    )
    complete = not missing and not duplicates

    reasons = []
    if over_quota:
        for cert in (projection_cert, score_cert):
            for scope in cert.scopes:
                if cert.byte_peak > cert.budgets[scope]:
                    reasons.append(
                        f"{cert.stage_id} scope {scope!r} peak {cert.byte_peak} "
                        f"exceeds budget {cert.budgets[scope]}"
                    )
    if over_tolerance:
        for cert in (projection_cert, score_cert):
            if cert.first_failing_coordinate is not None:
                sample_id, record = cert.first_failing_coordinate
                reasons.append(
                    f"{cert.stage_id} earliest failure at {sample_id} coordinate "
                    f"{record.coordinate}: error interval {record.interval} vs "
                    f"tolerance {record.tolerance}"
                )
    if not complete:
        reasons.append(
            f"missing={list(missing)} duplicates={sorted(set(duplicates))}"
        )

    if over_quota:
        status = "over_quota"
    elif complete and over_tolerance:
        status = "over_tolerance"
    elif complete:
        status = "deliverable"
    else:
        status = "undecided"

    return PlacementVerdict(
        placement_id,
        status,
        (projection_cert, score_cert),
        scope_peaks,
        projection_inputs,
        tuple(sorted(covered)),
        missing,
        tuple(sorted(set(duplicates))),
        tuple(reasons),
    )


def capacity_verdict(order, placement_id, projection):
    """Adjudicate capacity from a pre-execution static projection.

    A projection whose scope peak exceeds the quota is a confirmed
    over-quota placement even though no runtime receipt exists yet; this is
    the only verdict that can be issued before any sample is executed.
    """
    scope_peaks = {
        scope.scope: scope.projected_peak for scope in projection.scopes
    }
    reasons = tuple(
        f"scope {scope.scope!r} projected peak {scope.projected_peak} "
        f"exceeds budget {scope.budget}"
        for scope in projection.scopes
        if not scope.within_budget
    )
    status = "over_quota" if not projection.within_budget else "undecided"
    return PlacementVerdict(
        placement_id,
        status,
        (),
        scope_peaks,
        order.input_bytes,
        (),
        tuple(order.sample_ids),
        (),
        reasons,
    )


def adjudicate(verdicts):
    """Apply the stop-signal rule across placement verdicts.

    * every placement confirmed over quota -> ``capacity_insufficient``
    * at least one in-budget placement exists and every placement not yet
      proven over quota is proven over tolerance -> ``precision_insufficient``
    * otherwise -> ``certification_pending`` with the undecided placement ids
    """
    if not verdicts:
        return {
            "outcome": "certification_pending",
            "undecided": [],
        }
    if all(verdict.status == "over_quota" for verdict in verdicts):
        return {
            "outcome": "capacity_insufficient",
            "undecided": [],
        }
    in_budget = [
        verdict
        for verdict in verdicts
        if verdict.status != "over_quota"
    ]
    if in_budget and all(
        verdict.status == "over_tolerance" for verdict in in_budget
    ):
        return {
            "outcome": "precision_insufficient",
            "undecided": [],
        }
    return {
        "outcome": "certification_pending",
        "undecided": [
            verdict.placement_id
            for verdict in verdicts
            if verdict.status == "undecided"
        ],
    }
