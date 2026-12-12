"""Render a batch delivery and each end's offline resource account."""

from dataclasses import dataclass


@dataclass(frozen=True)
class EndReport:
    end: str
    peak: int
    expected_peak: int
    budget: int
    fits: bool


def end_reports(delivery):
    reports = []
    for name in sorted(delivery.accounts):
        row = delivery.accounts[name]
        reports.append(
            EndReport(
                name,
                row["peak"],
                row["expected_peak"],
                row["budget"],
                row["peak"] <= row["budget"],
            )
        )
    return tuple(reports)


def summary(delivery):
    lines = [f"batch {delivery.batch}: {'delivered' if delivery.ok else 'refused'}"]
    for reading in delivery.readings:
        body = ", ".join(repr(value) for value in reading.values)
        lines.append(f"  {reading.sample} [{', '.join(reading.output)}] = ({body})")
    for report in end_reports(delivery):
        mark = "ok" if report.fits else "over budget"
        lines.append(
            f"  end {report.end}: peak {report.peak}"
            f" (geometry {report.expected_peak}, budget {report.budget}) {mark}"
        )
    for issue in delivery.issues:
        lines.append(f"  issue {issue}")
    return "\n".join(lines)
