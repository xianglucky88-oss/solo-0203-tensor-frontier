"""Human- and machine-readable certification reports for a placement.

The report is derived only from immutable work-order data and receipts, so a
reviewer can re-derive every number independently.  It lists the original
input bytes separately from the temporary resident-byte peak per execution
scope and, for each stage, the values actually saved and read back at the
endpoint alongside the per-coordinate absolute-error interval and tolerance.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class CoordinateRow:
    sample_id: object
    stage_id: str
    coordinate: tuple
    expected: float
    saved: float
    readback: float
    actual_error: float
    interval_low: float
    interval_high: float
    interval_upper: float
    tolerance: float
    within_tolerance: bool


def build_report(order, verdict):
    """Structure a :class:`PlacementVerdict` into independently checkable rows."""
    stages = {}
    for certification in verdict.stage_certifications:
        rows = []
        for sample_id, error in certification.coordinate_errors:
            low, high = error.interval
            rows.append(
                CoordinateRow(
                    sample_id,
                    certification.stage_id,
                    error.coordinate,
                    error.expected,
                    error.actual_saved,
                    error.actual_readback,
                    error.actual_error,
                    low,
                    high,
                    max(abs(high - error.expected), abs(error.expected - low)),
                    error.tolerance,
                    error.within_tolerance,
                )
            )
        stages[certification.stage_id] = {
            "scopes": certification.scopes,
            "byte_peak": certification.byte_peak,
            "budgets": certification.budgets,
            "within_budget": certification.within_budget,
            "within_tolerance": certification.within_tolerance,
            "earliest_failure": certification.first_failing_coordinate,
            "coordinate_rows": tuple(rows),
        }

    return {
        "order_id": order.order_id,
        "placement_id": verdict.placement_id,
        "status": verdict.status,
        "scope_temporary_peaks": verdict.scope_peaks,
        "original_input_bytes": verdict.input_bytes,
        "sample_ids": verdict.sample_ids,
        "missing_samples": verdict.missing_samples,
        "duplicate_samples": verdict.duplicate_samples,
        "stages": stages,
        "reasons": verdict.reasons,
    }


def format_report(report, coordinate_limit=4):
    """Render a compact text version; full rows stay available in the dict."""
    lines = [
        f"order={report['order_id']} placement={report['placement_id']} "
        f"status={report['status']}",
        f"original input bytes (separate): {report['original_input_bytes']}",
        "temporary resident-byte peaks per scope: "
        + ", ".join(
            f"{scope}={peak}" for scope, peak in report["scope_temporary_peaks"].items()
        ),
    ]
    for stage_id, detail in report["stages"].items():
        lines.append(
            f"[{stage_id}] budget_ok={detail['within_budget']} "
            f"tolerance_ok={detail['within_tolerance']} "
            f"peak={detail['byte_peak']} coords={len(detail['coordinate_rows'])}"
        )
        for row in detail["coordinate_rows"][:coordinate_limit]:
            lines.append(
                f"  {row.sample_id} {row.coordinate}: "
                f"saved={row.saved!r} readback={row.readback!r} "
                f"err={row.actual_error:.3e} interval=[{row.interval_low:.3e},"
                f"{row.interval_high:.3e}] tol={row.tolerance:.0e}"
            )
        if detail["earliest_failure"] is not None:
            sample_id, error = detail["earliest_failure"]
            lines.append(
                f"  earliest failure: {sample_id} {error.coordinate} "
                f"interval {error.interval} exceeds {error.tolerance}"
            )
    for reason in report["reasons"]:
        lines.append(f"reason: {reason}")
    return "\n".join(lines)
