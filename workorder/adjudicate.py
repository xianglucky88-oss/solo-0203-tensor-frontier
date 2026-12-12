"""Cutoff-aware adjudication of certification receipts.

The work-order rules (verbatim semantics from the ticket):

* If at least one arrangement already has a qualified reading whose error
  interval supports acceptance -> DELIVER that arrangement (all qualified
  arrangements are returned when more than one is complete).
* If every arrangement has been verified to exceed the resident byte quota
  -> CAPACITY_INSUFFICIENT (容量不足).
* If at least one arrangement fits the quota and every *fitting* arrangement
  has been verified to exceed its coordinate error limits ->
  PRECISION_INSUFFICIENT (精度不足).
* Everything still undecided when the verifier's stop signal arrives ->
  UNDETERMINED (认证未定), naming the arrangements without a terminal
  certification receipt.  Unfinished checks are never counted as failures.

The adjudicator only reads receipts that have actually been received (files
present and carrying a terminal status).  A stop/cutoff record is an explicit
input so the accounting is auditable.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

TERMINAL_STATUSES = {"qualified", "capacity_exceeded", "precision_exceeded"}


@dataclass
class Cutoff:
    signal_id: str
    received_receipt_ids: tuple[str, ...]
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "stop_signal_id": self.signal_id,
            "received_receipt_ids": list(self.received_receipt_ids),
            "note": self.note,
        }


def load_receipts(receipts_dir: str | Path) -> dict[str, dict[str, Any]]:
    """Load every certification receipt file in a receipts directory."""
    receipts: dict[str, dict[str, Any]] = {}
    directory = Path(receipts_dir)
    if not directory.exists():
        return receipts
    for path in sorted(directory.glob("*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        arr_id = payload.get("arrangement_id") or path.stem
        receipts[arr_id] = payload
    return receipts


def adjudicate(
    arrangement_ids: list[str] | tuple[str, ...],
    receipts: dict[str, dict[str, Any]],
    cutoff: Cutoff | None = None,
) -> dict[str, Any]:
    """Apply the ticket decision rules to received receipts."""
    ids = tuple(arrangement_ids)
    received: dict[str, dict[str, Any]] = {}
    nonterminal: list[str] = []
    for arr_id in ids:
        rec = receipts.get(arr_id)
        if rec is None:
            continue
        status = rec.get("status")
        if status in TERMINAL_STATUSES:
            received[arr_id] = rec
        else:
            nonterminal.append(arr_id)

    # The cutoff may name exactly which receipts the verifier has received.
    if cutoff is not None:
        visible = set(cutoff.received_receipt_ids)
        received = {k: v for k, v in received.items() if k in visible}
        nonterminal = [a for a in nonterminal if a in visible]
        missing = [a for a in ids if a not in received and a not in nonterminal]
    else:
        missing = [a for a in ids if a not in received and a not in nonterminal]

    qualified = [a for a, r in received.items() if r["status"] == "qualified"]
    capacity_over = [a for a, r in received.items() if r["status"] == "capacity_exceeded"]
    precision_over_fitting = [
        a for a, r in received.items() if r["status"] == "precision_exceeded"
    ]
    # Fitting arrangements are those whose byte gate passed: qualified plus
    # precision-exceeded (a precision verdict is only issued after capacity).
    fitting = qualified + precision_over_fitting
    pending = missing + nonterminal

    result: dict[str, Any] = {
        "arrangement_order": list(ids),
        "receipts_received": sorted(received.keys()),
        "receipts_pending": pending,
        "qualified_arrangements": qualified,
        "capacity_exceeded_arrangements": capacity_over,
        "precision_exceeded_fitting_arrangements": precision_over_fitting,
        "fitting_arrangements": fitting,
        "cutoff": cutoff.to_dict() if cutoff else None,
    }

    # Rule 1: a usable qualified reading exists -> deliver.
    if qualified:
        result["verdict"] = "DELIVER"
        result["verdict_zh"] = "交付合格布置"
        result["deliverable_arrangements"] = qualified
        result["decision_basis"] = (
            "at least one arrangement has a terminal qualified receipt with "
            "certified error intervals supporting every coordinate limit"
        )
        if pending:
            result["pending_at_cutoff"] = pending
            result["decision_basis"] += (
                f"; note: {pending} had no terminal receipt at the stop signal "
                "and remain 未定 (their unfinished checks are not failures)"
            )
        return result

    all_terminal = not pending and len(received) == len(ids)

    # Rule 2: every arrangement verified over the resident byte quota.
    if all_terminal and len(capacity_over) == len(ids):
        result["verdict"] = "CAPACITY_INSUFFICIENT"
        result["verdict_zh"] = "容量不足"
        result["decision_basis"] = (
            "every allowed arrangement was verified to exceed its actual "
            "resident-byte quota at the claim-before-release coexistence peak"
        )
        return result

    # Rule 3: at least one fits and every fitting arrangement fails precision.
    if all_terminal and fitting and len(precision_over_fitting) == len(fitting):
        result["verdict"] = "PRECISION_INSUFFICIENT"
        result["verdict_zh"] = "精度不足"
        result["decision_basis"] = (
            "at least one arrangement fits the byte quota, but every fitting "
            "arrangement was verified (interval upper bound) beyond its "
            "per-coordinate absolute error limit"
        )
        return result

    # Rule 4: still undetermined at cutoff.
    result["verdict"] = "CERTIFICATION_UNDETERMINED"
    result["verdict_zh"] = "认证未定"
    result["undetermined_arrangements"] = pending
    result["decision_basis"] = (
        "no qualified receipt yet and the remaining arrangements lack terminal "
        "certification receipts at the stop signal; unfinished verification "
        "is not counted as a judged failure"
    )
    return result


def write_verdict(path: str | Path, verdict: dict[str, Any]) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(verdict, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)
    return path
