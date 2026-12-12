"""Command line entry point for the work-order certification pipeline.

Usage::

    python3 -m workorder.cli run --spec workorder/data/workorder.json \
        --out workorder/out [--stop-signal STOP-LOCAL]
    python3 -m workorder.cli run-bundle --spec workorder/data/workorder_drills.json \
        --out workorder/out_drills
    python3 -m workorder.cli adjudicate --spec workorder/data/workorder.json \
        --receipts workorder/out/receipts
    python3 -m workorder.cli selftest
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .adjudicate import Cutoff, adjudicate, load_receipts, write_verdict
from .device import certify_arrangement
from .formats import selfcheck_ieee_against_struct
from .recheck import recheck_out
from .report import render_report, write_report
from .workorder import load_work_order


def _cmd_run(args: argparse.Namespace) -> int:
    wo = load_work_order(args.spec)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    receipts: dict[str, dict] = {}
    for arr in wo.arrangements:
        receipt = certify_arrangement(wo, arr, out_dir)
        receipts[arr.arr_id] = receipt
        print(
            f"[certify] {arr.arr_id:8s} {arr.device_id:10s} {arr.format_id:14s} "
            f"status={receipt['status']:22s} bytes_peak={receipt['byte_residency']['byte_peak']:>4d}/"
            f"{arr.byte_quota:<4d} "
            f"errors=" + ",".join(
                f"{c['actual_abs_error_decimal']:g}" for c in receipt["coordinate_certificates"]
            )
        )

    cutoff = Cutoff(
        signal_id=args.stop_signal,
        received_receipt_ids=tuple(receipts.keys()),
        note="local certification run completed; all terminal receipts written before adjudication",
    )
    verdict = adjudicate([a.arr_id for a in wo.arrangements], receipts, cutoff)
    write_verdict(out_dir / "verdict.json", verdict)

    report = render_report(wo, receipts, verdict, spec_path=Path(args.spec).resolve(), out_dir=out_dir.resolve())
    report_path = write_report(out_dir / "REPORT.md", report)
    answer = {
        "work_order_id": wo.work_order_id,
        "verdict": verdict["verdict"],
        "verdict_zh": verdict["verdict_zh"],
        "decision_basis": verdict["decision_basis"],
        "deliverable_arrangements": verdict.get("deliverable_arrangements", []),
        "receipts": {
            arr_id: {
                "status": r["status"],
                "reason": r["reason"],
                "byte_peak": r["byte_residency"]["byte_peak"],
                "quota": r["byte_residency"]["quota_bytes"],
                "capacity_ok": r["byte_residency"]["capacity_ok"],
                "coordinates": [
                    {
                        "index": c["coordinate_index"],
                        "coord": c["coordinate"],
                        "reference": c["reference_exact"],
                        "readback": c["readback_exact"],
                        "actual_abs_error": c["actual_abs_error_exact"],
                        "interval": c["certified_error_interval"],
                        "interval_decimal": c["certified_interval_decimal"],
                        "tol": c["absolute_tolerance"],
                        "covers": c["interval_covers_actual_error"],
                        "interval_supports": c["interval_upper_within_tolerance"],
                    }
                    for c in r["coordinate_certificates"]
                ],
            }
            for arr_id, r in receipts.items()
        },
        "cutoff": verdict["cutoff"],
        "pending": verdict["receipts_pending"],
    }
    (out_dir / "answer.json").write_text(
        json.dumps(answer, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"\n[verdict] {verdict['verdict_zh']} ({verdict['verdict']})")
    print(f"[write] {report_path}")
    print(f"[write] {out_dir / 'verdict.json'}")
    print(f"[write] {out_dir / 'answer.json'}")
    return 0


def _cmd_adjudicate(args: argparse.Namespace) -> int:
    wo = load_work_order(args.spec)
    receipts = load_receipts(args.receipts)
    cutoff = Cutoff(
        signal_id=args.stop_signal or "MANUAL-CUTOFF",
        received_receipt_ids=tuple(sorted(receipts.keys())),
        note="adjudication over receipt directory at stop signal",
    )
    verdict = adjudicate([a.arr_id for a in wo.arrangements], receipts, cutoff)
    out = Path(args.output or Path(args.receipts).parent / "verdict.json")
    write_verdict(out, verdict)
    print(json.dumps(verdict, ensure_ascii=False, indent=2))
    print(f"[write] {out}")
    return 0


def _cmd_run_bundle(args: argparse.Namespace) -> int:
    bundle = json.loads(Path(args.spec).read_text(encoding="utf-8"))
    if bundle.get("schema") != "tf-workorder-bundle/1":
        raise ValueError("expected tf-workorder-bundle/1")
    base_out = Path(args.out)
    overall = []
    for wo_spec in bundle["work_orders"]:
        wo_path = Path(args.spec).parent / wo_spec["file"]
        wo = load_work_order(wo_path)
        out_dir = base_out / wo.work_order_id
        receipts = {}
        for arr in wo.arrangements:
            receipt = certify_arrangement(wo, arr, out_dir)
            receipts[arr.arr_id] = receipt
            print(
                f"[bundle] {wo.work_order_id} {arr.arr_id:8s} {arr.format_id:14s} "
                f"-> {receipt['status']} bytes={receipt['byte_residency']['byte_peak']}/{arr.byte_quota}"
            )
        cutoff = Cutoff(
            signal_id=f"BUNDLE-{wo.work_order_id}",
            received_receipt_ids=tuple(receipts.keys()),
            note="bundle drill run complete",
        )
        verdict = adjudicate([a.arr_id for a in wo.arrangements], receipts, cutoff)
        write_verdict(out_dir / "verdict.json", verdict)
        report = render_report(wo, receipts, verdict, spec_path=wo_path.resolve(), out_dir=out_dir.resolve())
        write_report(out_dir / "REPORT.md", report)
        overall.append({"work_order_id": wo.work_order_id, "verdict": verdict["verdict"],
                        "verdict_zh": verdict["verdict_zh"],
                        "arrangements": {a: receipts[a]["status"] for a in receipts}})
        print(f"[bundle] {wo.work_order_id} => {verdict['verdict_zh']}")
    (base_out / "bundle_summary.json").write_text(
        json.dumps(overall, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(overall, ensure_ascii=False, indent=2))
    return 0


def _cmd_selftest(args: argparse.Namespace) -> int:
    from .selftest import run_selftest

    return run_selftest()


def _cmd_recheck(args: argparse.Namespace) -> int:
    problems = recheck_out(args.out, args.spec)
    return 1 if problems else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python3 -m workorder.cli")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_run = sub.add_parser("run", help="certify one work order and adjudicate")
    p_run.add_argument("--spec", required=True)
    p_run.add_argument("--out", required=True)
    p_run.add_argument("--stop-signal", default="STOP-LOCAL-RUN-COMPLETE")
    p_run.set_defaults(func=_cmd_run)

    p_adj = sub.add_parser("adjudicate", help="adjudicate an existing receipts directory")
    p_adj.add_argument("--spec", required=True)
    p_adj.add_argument("--receipts", required=True)
    p_adj.add_argument("--output", default=None)
    p_adj.add_argument("--stop-signal", default=None)
    p_adj.set_defaults(func=_cmd_adjudicate)

    p_bundle = sub.add_parser("run-bundle", help="certify a bundle of drill work orders")
    p_bundle.add_argument("--spec", required=True)
    p_bundle.add_argument("--out", required=True)
    p_bundle.set_defaults(func=_cmd_run_bundle)

    p_self = sub.add_parser("selftest", help="rounder, interval and adjudication branch checks")
    p_self.set_defaults(func=_cmd_selftest)

    p_recheck = sub.add_parser("recheck", help="independently re-verify written artifacts on disk")
    p_recheck.add_argument("--spec", required=True)
    p_recheck.add_argument("--out", required=True)
    p_recheck.set_defaults(func=_cmd_recheck)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
