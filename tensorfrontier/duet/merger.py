"""Merge scattered endpoint receipts without holding original tensors.

The merger only knows work orders and receipts.  It enforces, per order and
sample:

* every receipt binds the expected order id, sample id, split axis, result
  axis order/shape, input versions, and unbroken seal;
* receipts are a disjoint, gapless, in-bounds exact cover of the split axis;
* duplicate submissions of the same coverage collapse to one copy, while the
  same coverage arriving with different payloads is a reported conflict, never
  silently averaged or dropped;
* incompatible input versions are reported separately;
* each endpoint's claimed peak fits the order cap.

Only when *all* checks pass are the finite partials summed per output
element with cancellation-safe exact summation.  No gap is ever treated as
zero.
"""

import math
from dataclasses import dataclass, field

from .receipt import Receipt
from .summing import cancellable_fsum
from .workorder import ENDPOINTS


class MergeFailure(Exception):
    def __init__(self, code, detail, *, conflicts=None):
        super().__init__(f"{code}: {detail}")
        self.code = code
        self.detail = detail
        self.conflicts = tuple(conflicts or ())


@dataclass
class MergeReport:
    order_id: str
    sample_id: str
    output_axes: tuple
    output_shape: tuple
    values: tuple
    accepted_receipts: tuple
    duplicate_receipts: tuple
    per_endpoint_peak: dict
    warnings: tuple = field(default_factory=tuple)

    @property
    def success(self):
        return True


def _receipt_matches_order(order, receipt):
    if receipt.order_id != order.order_id:
        return "order_id mismatch"
    if receipt.sample_id != order.sample_id:
        return "sample_id mismatch"
    if receipt.split_axis != order.split_axis:
        return "split axis mismatch"
    if receipt.output_axes != order.output_axes:
        return "result axis order mismatch"
    if receipt.output_shape != order.output_shape:
        return "result shape mismatch"
    return None


def _version_matches(order, endpoint, receipt):
    expected = order.input_versions[endpoint]
    return (
        receipt.slice_versions == expected["slice"]
        and receipt.shared_versions == expected["shared"]
    )


def merge(order, receipts):
    """Return a :class:`MergeReport` or raise :class:`MergeFailure`."""
    accepted = []
    duplicates = []
    version_conflicts = []
    payload_conflicts = []
    budget_breaches = []
    by_coverage = {}
    endpoint_peaks = {e: 0 for e in ENDPOINTS}
    endpoint_receipt_counts = {e: 0 for e in ENDPOINTS}

    seen_identity = set()

    for raw in receipts:
        receipt = raw if isinstance(raw, Receipt) else Receipt.from_json(raw)

        binding_error = _receipt_matches_order(order, receipt)
        if binding_error:
            raise MergeFailure("BINDING_ERROR", binding_error)
        if receipt.endpoint not in ENDPOINTS:
            raise MergeFailure("UNKNOWN_ENDPOINT", receipt.endpoint)

        if not _version_matches(order, receipt.endpoint, receipt):
            version_conflicts.append(
                {
                    "endpoint": receipt.endpoint,
                    "coverage": receipt.coverage,
                    "slice_versions": receipt.slice_versions,
                    "shared_versions": receipt.shared_versions,
                }
            )

        if receipt.peak_elements > receipt.cap or receipt.cap != order.budget_caps[receipt.endpoint]:
            budget_breaches.append(
                {
                    "endpoint": receipt.endpoint,
                    "coverage": receipt.coverage,
                    "peak": receipt.peak_elements,
                    "cap": receipt.cap,
                }
            )
        endpoint_peaks[receipt.endpoint] = max(
            endpoint_peaks[receipt.endpoint], receipt.peak_elements
        )
        endpoint_receipt_counts[receipt.endpoint] += 1

        lo, hi = receipt.coverage
        seg_lo, seg_hi = order.segments[receipt.endpoint]
        if not (seg_lo <= lo < hi <= seg_hi):
            raise MergeFailure(
                "COVERAGE_OUT_OF_BOUNDS",
                f"{receipt.endpoint} receipt {receipt.coverage} outside {order.segments[receipt.endpoint]}",
            )

        identity = (receipt.endpoint, lo, hi)
        if identity in seen_identity:
            prior = by_coverage[identity]
            if prior == receipt:
                duplicates.append(identity)
                continue
            payload_conflicts.append(
                {
                    "endpoint": receipt.endpoint,
                    "coverage": (lo, hi),
                    "reason": "identical coverage with different receipt payload or metadata",
                }
            )
            continue
        seen_identity.add(identity)
        by_coverage[identity] = receipt

    if payload_conflicts:
        raise MergeFailure(
            "CONFLICTING_PARTIALS",
            "same coverage reported with different results",
            conflicts=payload_conflicts,
        )
    if version_conflicts:
        raise MergeFailure(
            "INCOMPATIBLE_INPUT_VERSIONS",
            "receipts computed from unauthorized input versions",
            conflicts=version_conflicts,
        )
    if budget_breaches:
        raise MergeFailure(
            "BUDGET_VIOLATION",
            "endpoint peak exceeded the work order cap",
            conflicts=budget_breaches,
        )

    # Exact-cover check over the whole split axis, allowing fine sub-blocks.
    covered = sorted((lo, hi, endpoint) for (endpoint, lo, hi) in by_coverage)
    cursor = 0
    for lo, hi, endpoint in covered:
        if lo != cursor:
            raise MergeFailure(
                "INCOMPLETE_COVERAGE",
                f"gap or overlap before [{lo}, {hi}) from {endpoint}; no empty slot is treated as zero",
            )
        cursor = hi
    if cursor != order.split_size:
        raise MergeFailure(
            "INCOMPLETE_COVERAGE",
            f"only covered [0, {cursor}) of split axis of size {order.split_size}",
        )

    # Adjacent blocks from different endpoints must meet exactly at the cut.
    for endpoint in ENDPOINTS:
        own = sorted((lo, hi) for (ep, lo, hi) in by_coverage if ep == endpoint)
        if not own:
            raise MergeFailure("MISSING_ENDPOINT", f"no receipts from endpoint {endpoint}")
        lo0, _ = own[0]
        _, hi_last = own[-1]
        if lo0 != order.segments[endpoint][0] or hi_last != order.segments[endpoint][1]:
            raise MergeFailure(
                "INCOMPLETE_COVERAGE",
                f"endpoint {endpoint} does not fully cover its ordered segment",
            )

    output_size = 1
    for size in order.output_shape:
        output_size *= size
    partials = [[] for _ in range(output_size)]
    for lo, hi, endpoint in covered:
        receipt = by_coverage[(endpoint, lo, hi)]
        for flat, value in enumerate(receipt.values):
            if not math.isfinite(value):
                raise MergeFailure(
                    "NONFINITE_PARTIAL",
                    f"receipt {(endpoint, lo, hi)} carries non-finite value",
                )
            partials[flat].append(value)

    values = tuple(cancellable_fsum(bucket) for bucket in partials)
    return MergeReport(
        order_id=order.order_id,
        sample_id=order.sample_id,
        output_axes=order.output_axes,
        output_shape=order.output_shape,
        values=values,
        accepted_receipts=tuple(
            (endpoint, lo, hi) for (lo, hi, endpoint) in covered
        ),
        duplicate_receipts=tuple(duplicates),
        per_endpoint_peak=dict(endpoint_peaks),
    )
