"""Built-in verification for the work-order certification pipeline.

Run with ``python3 -m workorder.cli selftest`` or ``python3 -m workorder.selftest``.

It checks:

* the exact IEEE rounding emulation against ``struct`` on tens of thousands
  of rational values (fp16/fp32);
* the primary work order end to end (one qualified fp16 arrangement, one
  byte-exceeding fp32 arrangement, interval coverage, ledger consistency);
* the three drill work orders produce CAPACITY_INSUFFICIENT /
  PRECISION_INSUFFICIENT / DELIVER-with-two-qualified verdicts;
* the cutoff/pending rule and synthetic adjudication branches.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

from .adjudicate import Cutoff, adjudicate
from .device import certify_arrangement
from .formats import selfcheck_ieee_against_struct
from .workorder import load_work_order

DATA = Path(__file__).resolve().parent / "data"


def _certify_all(spec_name: str, tmp: Path):
    wo = load_work_order(DATA / spec_name)
    receipts = {}
    for arr in wo.arrangements:
        receipts[arr.arr_id] = certify_arrangement(wo, arr, tmp / wo.work_order_id)
    return wo, receipts


def run_selftest() -> int:
    checks = 0

    def expect(condition: bool, message: str) -> None:
        nonlocal checks
        if not condition:
            raise AssertionError(f"SELFTEST FAIL: {message}")
        checks += 1
        print(f"  ok  {message}")

    print("[1] IEEE rounding emulation vs struct")
    for msg in selfcheck_ieee_against_struct(trials=12000):
        print("   ", msg)
        checks += 1

    with tempfile.TemporaryDirectory(prefix="wo-selftest-") as td:
        tmp = Path(td)

        print("[2] primary work order WO-TF-20261212-01")
        wo, rec = _certify_all("workorder.json", tmp)
        a = rec["ALLOC_ALPHA_FP16"]
        b = rec["ALLOC_BETA_FP32"]
        expect(a["status"] == "qualified", f"fp16 arrangement qualified (got {a['status']})")
        expect(b["status"] == "capacity_exceeded", f"fp32 arrangement capacity_exceeded (got {b['status']})")
        expect(a["byte_residency"]["byte_peak"] == 20, "fp16 byte peak is 20 B (10 slots x 2)")
        expect(b["byte_residency"]["byte_peak"] == 40, "fp32 byte peak is 40 B (10 slots x 4)")
        expect(a["byte_residency"]["capacity_ok"] is True, "fp16 within 32 B quota")
        expect(b["byte_residency"]["capacity_ok"] is False, "fp32 over 32 B quota")
        expect(a["logical_ledger"]["ledger_consistent"] is True, "library journal replay consistent")
        expect(b["plan"]["logical_peak_slots"] == a["plan"]["logical_peak_slots"] == 10,
               "both arrangements share logical peak 10 slots")
        expect(a["plan"]["signature"] == b["plan"]["signature"],
               "plan cost receipts identical across devices")
        for c in a["coordinate_certificates"]:
            expect(c["interval_covers_actual_error"], f"primary A coord {c['coordinate_index']} interval covers error")
            expect(c["actual_abs_error_exact"]["num"] == 0, f"primary A coord {c['coordinate_index']} exact error zero")
            expect(c["interval_upper_within_tolerance"], f"primary A coord {c['coordinate_index']} interval supports tau=1")
        verdict = adjudicate([x.arr_id for x in wo.arrangements], rec,
                             Cutoff("STOP-SELFTEST", tuple(rec)))
        expect(verdict["verdict"] == "DELIVER", f"primary verdict DELIVER (got {verdict['verdict']})")
        expect(verdict["deliverable_arrangements"] == ["ALLOC_ALPHA_FP16"], "deliver fp16 arrangement only")

        print("[3] capacity drill -> 容量不足")
        woc, rc = _certify_all("workorder_capacity.json", tmp)
        for arr_id, r in rc.items():
            expect(r["status"] == "capacity_exceeded", f"{arr_id} capacity_exceeded (got {r['status']})")
        vc = adjudicate([x.arr_id for x in woc.arrangements], rc, Cutoff("STOP-CAP", tuple(rc)))
        expect(vc["verdict"] == "CAPACITY_INSUFFICIENT", f"capacity drill verdict (got {vc['verdict']})")

        print("[4] precision drill -> 精度不足")
        wop, rp = _certify_all("workorder_precision.json", tmp)
        for arr_id, r in rp.items():
            expect(r["byte_residency"]["capacity_ok"] is True, f"{arr_id} fits byte quota")
            expect(r["status"] == "precision_exceeded", f"{arr_id} precision_exceeded (got {r['status']})")
        # deterministic real errors on the coarse formats
        e4m3 = rp["PREC-A-E4M3"]["coordinate_certificates"]
        expect(e4m3[0]["actual_abs_error_exact"]["num"] == 1, "E4M3 coord0 exact error = 1 (tie rounds -21->-20)")
        s8 = rp["PREC-B-S8G2"]["coordinate_certificates"]
        # Exact recorded inputs; only the three node handoffs are quantized.
        # K=(-1,2,-2) -> (-2,2,-2); AK and root then give readback
        # (-22, 8, -28, 4) vs exact (-21,12,-26,12) -> errors [1,4,2,8].
        expect([c["actual_abs_error_exact"]["num"] for c in s8] == [1, 4, 2, 8],
               f"S8-grid2 exact coordinate errors = [1,4,2,8] (got {[c['actual_abs_error_exact']['num'] for c in s8]})")
        e4m3_all = [c["actual_abs_error_exact"]["num"] for c in e4m3]
        expect(e4m3_all == [1, 0, 0, 0], f"E4M3 exact errors = [1,0,0,0] (got {e4m3_all})")
        for r in rp.values():
            for c in r["coordinate_certificates"]:
                expect(c["interval_covers_actual_error"], f"precision drill interval coverage {r['arrangement_id']} c{c['coordinate_index']}")
        vp = adjudicate([x.arr_id for x in wop.arrangements], rp, Cutoff("STOP-PREC", tuple(rp)))
        expect(vp["verdict"] == "PRECISION_INSUFFICIENT", f"precision drill verdict (got {vp['verdict']})")

        print("[5] both-qualified drill -> DELIVER with two readings")
        wob, rb = _certify_all("workorder_both_qualified.json", tmp)
        expect(rb["BOTH-A-FP16"]["status"] == "qualified", "fp16 drill qualified")
        expect(rb["BOTH-B-FP32"]["status"] == "qualified", "fp32 drill qualified")
        vb = adjudicate([x.arr_id for x in wob.arrangements], rb, Cutoff("STOP-BOTH", tuple(rb)))
        expect(vb["verdict"] == "DELIVER" and len(vb["deliverable_arrangements"]) == 2,
               "both-qualified drill delivers both arrangements")
        for arr_id, r in rb.items():
            for c in r["coordinate_certificates"]:
                expect(c["interval_covers_actual_error"], f"both-qualified {arr_id} c{c['coordinate_index']} covers")
                expect(c["interval_upper_within_tolerance"], f"both-qualified {arr_id} c{c['coordinate_index']} within common tau")
                expect(c["reference_exact"] == [-21, 12, -26, 12][c["coordinate_index"]], "common centralized reference")

        print("[6] cutoff / pending semantics")
        # Only the first capacity receipt has arrived at the stop signal.
        partial = {"CAP-A-FP16": rc["CAP-A-FP16"]}
        vpend = adjudicate(
            ["CAP-A-FP16", "CAP-B-FP32"], partial,
            Cutoff("STOP-EARLY", ("CAP-A-FP16",)),
        )
        expect(vpend["verdict"] == "CERTIFICATION_UNDETERMINED", f"partial cutoff -> undetermined (got {vpend['verdict']})")
        expect("CAP-B-FP32" in vpend["receipts_pending"], "pending arrangement named")
        # No receipts at all.
        vnone = adjudicate(["A", "B"], {}, Cutoff("STOP-EMPTY", ()))
        expect(vnone["verdict"] == "CERTIFICATION_UNDETERMINED" and set(vnone["receipts_pending"]) == {"A", "B"},
               "empty cutoff names both arrangements pending")
        # A qualified receipt already received -> deliver despite another pending.
        mixed = {"ALLOC_ALPHA_FP16": rec["ALLOC_ALPHA_FP16"]}
        vmix = adjudicate(["ALLOC_ALPHA_FP16", "ALLOC_BETA_FP32"], mixed,
                          Cutoff("STOP-MIX", ("ALLOC_ALPHA_FP16",)))
        expect(vmix["verdict"] == "DELIVER" and vmix["receipts_pending"] == ["ALLOC_BETA_FP32"],
               "qualified receipt at cutoff delivers; missing other stays pending note")

        print("[7] synthetic branch rules")
        def fake(status):
            return {"arrangement_id": "X", "status": status,
                    "coordinate_certificates": [{"interval_upper_within_tolerance": status == "qualified"}]}
        vcap2 = adjudicate(["X1", "X2"], {"X1": fake("capacity_exceeded"), "X2": fake("capacity_exceeded")})
        expect(vcap2["verdict"] == "CAPACITY_INSUFFICIENT", "synthetic all-capacity branch")
        vpre2 = adjudicate(["X1", "X2"], {"X1": fake("precision_exceeded"), "X2": fake("precision_exceeded")})
        expect(vpre2["verdict"] == "PRECISION_INSUFFICIENT", "synthetic all-fitting-precision-fail branch")
        vdel2 = adjudicate(["X1", "X2"], {"X1": fake("qualified"), "X2": fake("precision_exceeded")})
        expect(vdel2["verdict"] == "DELIVER" and vdel2["deliverable_arrangements"] == ["X1"],
               "synthetic one-qualified branch")

    print(f"\nSELFTEST PASS ({checks} assertions/checks)")
    return 0


if __name__ == "__main__":
    raise SystemExit(run_selftest())
