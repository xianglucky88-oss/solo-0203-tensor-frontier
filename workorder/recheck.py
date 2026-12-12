"""Independent on-disk re-verification of a certification run.

Unlike :mod:`workorder.selftest` (which exercises the in-memory engine), this
module reads the *written* work-order spec, receipt JSON, ``tf-handoff/1``
artifacts and verdict, then recomputes every decisive number from the saved
bit patterns and the precise input records:

* every handoff file's bits decode to its declared exact value and the saved
  value is exactly the public rounding of the contraction of its children's
  saved/readback values;
* the root readback, exact reference and per-coordinate errors match the
  receipt; the certified interval contains the exact error and its upper
  endpoint drives the tolerance gate;
* the logical journal replays and the byte peak / capacity gate / status are
  reproducible;
* the written verdict is what the cutoff adjudicator derives from the
  receipts actually present.

Exit code is 0 only when every check passes.
"""

from __future__ import annotations

import json
import sys
from fractions import Fraction as F
from pathlib import Path
from typing import Any

from tensorfrontier.ledger import replay as ledger_replay
from tensorfrontier.schedule import operations

from .adjudicate import Cutoff, adjudicate, load_receipts
from .formats import get_format
from .workorder import build_network, exact_integer_reference, load_work_order, resolve_plan


def _F(obj: dict[str, Any]) -> F:
    return F(obj["num"], obj["den"])


def _strides(sizes, axes):
    shape = [sizes[a] for a in axes]
    out, p = [], 1
    for d in reversed(shape):
        out.append(p)
        p *= d
    return tuple(reversed(out))


def recheck_out(out_dir: str | Path, spec_path: str | Path) -> list[str]:
    out_dir = Path(out_dir)
    wo = load_work_order(spec_path)
    network, operands = build_network(wo)
    receipts = load_receipts(out_dir / "receipts")
    problems: list[str] = []
    passed = 0

    def check(cond: bool, msg: str) -> None:
        nonlocal passed
        if not cond:
            problems.append(msg)
        else:
            passed += 1

    exact_ref = exact_integer_reference(operands, wo.output_axes)
    verdict_path = out_dir / "verdict.json"
    written_verdict = json.loads(verdict_path.read_text(encoding="utf-8")) if verdict_path.exists() else None

    for arr in wo.arrangements:
        tag = f"{arr.arr_id}"
        rec = receipts.get(arr.arr_id)
        check(rec is not None, f"[{tag}] receipt file present")
        if rec is None:
            continue
        fmt = get_format(arr.format_id)
        plan, _ = resolve_plan(network, arr.plan_id)

        # Index every handoff artifact on disk by node mask.
        handoff_by_mask: dict[int, dict[str, Any]] = {}
        for rel in rec["handoff_artifacts"]:
            p = out_dir / rel
            check(p.exists(), f"[{tag}] handoff artifact exists: {rel}")
            if not p.exists():
                continue
            doc = json.loads(p.read_text(encoding="utf-8"))
            check(doc["format"] == "tf-handoff/1", f"[{tag}] {rel} report format version")
            check(doc["storage_format"] == arr.format_id, f"[{tag}] {rel} format id")
            mask = doc["node_mask"]
            check(mask not in handoff_by_mask, f"[{tag}] unique handoff for mask {mask}")
            handoff_by_mask[mask] = doc
            for row in doc["values"]:
                decoded = fmt.decode(int(row["bits_hex"], 16))
                check(decoded == _F(row["stored_exact"]),
                      f"[{tag}] {rel} coord {row['index']} bits decode to stored exact value")

        # Replay the tree from on-disk child readbacks, and independently
        # recompute the rational interval certificate in the same postorder.
        arrays: dict[int, list[F]] = {
            1 << i: [F(int(v)) for v in t.values] for i, t in enumerate(operands)
        }
        round_inputs = bool(wo.raw.get("round_recorded_inputs_through_format", False))
        iv_arrays: dict[int, list[tuple[F, F]]] = {}
        for i, t in enumerate(operands):
            mask = 1 << i
            if round_inputs:
                iv_arrays[mask] = [
                    (lambda x, rho: (x - rho, x + rho))(F(int(v)), get_format(arr.format_id).rounding_radius(F(int(v))))
                    for v in t.values
                ]
            else:
                iv_arrays[mask] = [(F(int(v)), F(int(v))) for v in t.values]
        point_root: list[F] | None = None
        root_envelope: list[tuple[F, F]] | None = None
        for step in operations(plan):
            left, right = step.left, step.right
            lax = left.axes
            ls = _strides(network.sizes, lax)
            rax = None if right is None else right.axes
            rs = None if rax is None else _strides(network.sizes, rax)
            la = arrays[left.mask]
            ra = None if right is None else arrays[right.mask]
            ila = iv_arrays[left.mask]
            ira = None if right is None else iv_arrays[right.mask]
            domain = set(lax) | (set(rax) if rax else set())
            reduced = tuple(sorted(domain - set(step.axes)))
            from tensorfrontier.coordinates import indices as tf_indices

            pre_values: list[F] = []
            pre_intervals: list[tuple[F, F]] = []
            radii: list[F] = []
            for coord in tf_indices(network.sizes, step.axes):
                lookup = dict(zip(step.axes, coord))
                total = F(0)
                ilo, ihi = F(0), F(0)
                for hidden in tf_indices(network.sizes, reduced):
                    lookup.update(zip(reduced, hidden))
                    ia = sum(lookup[a] * s for a, s in zip(lax, ls))
                    if ra is None:
                        total += la[ia]
                        tl, th = ila[ia]
                    else:
                        ib = sum(lookup[a] * s for a, s in zip(rax, rs))
                        total += la[ia] * ra[ib]
                        al, ah = ila[ia]
                        bl, bh = ira[ib]  # type: ignore[index]
                        products = (al * bl, al * bh, ah * bl, ah * bh)
                        tl, th = min(products), max(products)
                    ilo += tl
                    ihi += th
                pre_values.append(total)
                pre_intervals.append((ilo, ihi))
                radii.append(fmt.round_exact(total).grid_step / 2)

            doc = handoff_by_mask.get(step.mask)
            check(doc is not None, f"[{tag}] handoff artifact for node mask {step.mask}")
            saved = [_F(row["stored_exact"]) for row in doc["values"]] if doc else []
            saved_bits = [int(row["bits_hex"], 16) for row in doc["values"]] if doc else []
            stored_intervals: list[tuple[F, F]] = []
            for ci, pre in enumerate(pre_values):
                rr = fmt.round_exact(pre)
                if doc is not None:
                    check(ci < len(saved) and saved[ci] == rr.value,
                          f"[{tag}] mask {step.mask} coord {ci} saved value == public rounding of recomputed contraction")
                    check(saved_bits[ci] == rr.bits,
                          f"[{tag}] mask {step.mask} coord {ci} bit pattern matches declared rounding rule")
                lo, hi = pre_intervals[ci]
                rho = radii[ci]
                stored_intervals.append((lo - rho, hi + rho))
            arrays[step.mask] = saved
            iv_arrays[step.mask] = stored_intervals
            if step.mask == network.full:
                point_root = saved
                root_envelope = stored_intervals

        check(point_root is not None and len(point_root) == len(exact_ref), f"[{tag}] root readback recomputed")
        certs = rec["coordinate_certificates"]
        recomputed_error_brackets: list[tuple[F, F]] = []
        if root_envelope is not None:
            for ci, y_int in enumerate(exact_ref):
                y = F(y_int)
                L, U = root_envelope[ci]
                e_lo = F(0) if L <= y <= U else min(abs(L - y), abs(U - y))
                e_hi = max(abs(L - y), abs(U - y))
                recomputed_error_brackets.append((e_lo, e_hi))
        for ci, c in enumerate(certs):
            y = F(exact_ref[ci])
            rb = point_root[ci] if point_root else None
            check(rb is not None and rb == _F(c["readback_exact"]),
                  f"[{tag}] coord {ci} receipt readback matches artifact replay")
            e = abs(rb - y) if rb is not None else None
            check(e == _F(c["actual_abs_error_exact"]), f"[{tag}] coord {ci} exact error matches")
            lo = _F(c["certified_error_interval"]["lo"])
            hi = _F(c["certified_error_interval"]["hi"])
            check(lo <= e <= hi, f"[{tag}] coord {ci} certified interval [{lo},{hi}] covers actual error {e}")
            if ci < len(recomputed_error_brackets):
                rlo, rhi = recomputed_error_brackets[ci]
                check((lo, hi) == (rlo, rhi),
                      f"[{tag}] coord {ci} interval endpoints independently recomputed ({rlo},{rhi}) == receipt ({lo},{hi})")
            tol = F(str(wo.tolerances[ci]))
            check((hi <= tol) == c["interval_upper_within_tolerance"],
                  f"[{tag}] coord {ci} interval tolerance gate consistent")
            check((e <= tol) == c["exact_error_within_tolerance"],
                  f"[{tag}] coord {ci} exact tolerance gate consistent")

        # Journal / byte / status reproduction.
        peak_slots, remaining = ledger_replay(tuple(tuple(row) for row in rec["logical_ledger"]["journal"]))
        check(peak_slots == rec["logical_ledger"]["replay_peak_slots"] == plan.peak,
              f"[{tag}] journal replay peak matches plan receipt")
        width = fmt.bytes_per_element
        live: dict[int, int] = {}
        byte_peak = 0
        for event, mask, slots, total in rec["logical_ledger"]["journal"]:
            if event == "claim":
                live[mask] = slots
            else:
                del live[mask]
            bt = sum(s * width for s in live.values())
            byte_peak = max(byte_peak, bt)
        br = rec["byte_residency"]
        check(byte_peak == br["byte_peak"], f"[{tag}] recomputed byte peak {byte_peak} == receipt {br['byte_peak']}")
        check((byte_peak <= arr.byte_quota) == br["capacity_ok"], f"[{tag}] capacity gate consistent")
        expected_status = (
            "qualified" if br["capacity_ok"] and rec["certificate_checks"]["all_interval_uppers_within_tolerance"]
            else "capacity_exceeded" if not br["capacity_ok"]
            else "precision_exceeded"
        )
        check(rec["status"] == expected_status,
              f"[{tag}] status {rec['status']} == recomputed {expected_status}")

        copy_rel = rec.get("output_readback_copy")
        if copy_rel:
            cp = out_dir / copy_rel
            check(cp.exists(), f"[{tag}] readback copy exists: {copy_rel}")
            if cp.exists():
                check(cp.read_bytes() == (out_dir / rec["output_readback_artifact"]).read_bytes(),
                      f"[{tag}] readback copy identical to root handoff artifact")

    # Verdict reproduction from the receipts on disk + written cutoff.
    if written_verdict is not None:
        cutoff_dict = written_verdict.get("cutoff")
        cutoff = None
        if cutoff_dict:
            cutoff = Cutoff(cutoff_dict["stop_signal_id"], tuple(cutoff_dict["received_receipt_ids"]),
                            cutoff_dict.get("note", ""))
        re_verdict = adjudicate([a.arr_id for a in wo.arrangements], receipts, cutoff)
        check(re_verdict["verdict"] == written_verdict["verdict"],
              f"verdict reproducible from receipts: {re_verdict['verdict']} == {written_verdict['verdict']}")
        check(re_verdict.get("deliverable_arrangements", []) == written_verdict.get("deliverable_arrangements", []),
              "deliverable list reproducible")

    print(f"recheck {out_dir}: {passed} checks passed, {len(problems)} problems")
    for p in problems:
        print("  PROBLEM:", p)
    return problems


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(prog="python3 -m workorder.recheck")
    parser.add_argument("--spec", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    problems = recheck_out(args.out, args.spec)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
