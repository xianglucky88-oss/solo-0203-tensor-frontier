"""Format-aware device execution and certification for one arrangement.

The execution reuses the project's validated binary plan and postorder
schedule (``tensorfrontier.schedule.operations``) and the authoritative
logical allocation journal (``tensorfrontier.execute.run`` +
``tensorfrontier.ledger.replay``).  On top of that it adds the two quantities
the old plan receipt cannot express:

1. **Actual resident bytes** -- every journal slot is charged at the chosen
   storage format width, with the claim-before-release coexistence preserved
   (the new result is live together with not-yet-released old intermediates).
   Original inputs are itemised separately.
2. **Measured readback and a reviewable error interval** -- every node
   result is rounded with the format's public rule, saved in the
   ``tf-handoff/1`` report format, read back from disk by its bit pattern,
   and the next node consumes the readback values.  A rigorous rational
   interval propagation of the public rounding envelopes brackets the true
   absolute error per output coordinate and is checked against the exact
   emulated error.
"""

from __future__ import annotations

import json
import shutil
from fractions import Fraction as F
from pathlib import Path
from typing import Any

from tensorfrontier.execute import run as library_run
from tensorfrontier.ledger import replay as ledger_replay
from tensorfrontier.schedule import operations

from .formats import Format, fraction_display, fraction_json, get_format, selfcheck_ieee_against_struct
from .workorder import (
    CERT_RECEIPT_VERSION,
    HANDOFF_FORMAT_VERSION,
    WorkOrder,
    Arrangement,
    build_network,
    coordinate_table,
    exact_integer_reference,
    resolve_plan,
    tree_sexpr,
    tree_signature,
)


def _strides(sizes, axes) -> tuple[int, ...]:
    shape = [sizes[a] for a in axes]
    strides: list[int] = []
    p = 1
    for dim in reversed(shape):
        strides.append(p)
        p *= dim
    return tuple(reversed(strides))


def _fj(x: F) -> dict[str, Any]:
    return fraction_json(x)


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=False) + "\n", encoding="utf-8")
    tmp.replace(path)


# ---------------------------------------------------------------------------
# Exact bit-level device execution with real save/readback handoff files.
# ---------------------------------------------------------------------------
class DeviceExecution:
    def __init__(self, wo: WorkOrder, arr: Arrangement, out_dir: Path):
        self.wo = wo
        self.arr = arr
        self.fmt: Format = get_format(arr.format_id)
        self.out_dir = out_dir
        self.handoff_dir = out_dir / "handoff" / arr.arr_id
        self.readback_dir = out_dir / "readback"
        self.handoff_dir.mkdir(parents=True, exist_ok=True)
        self.readback_dir.mkdir(parents=True, exist_ok=True)
        self.network, self.operands = build_network(wo)
        self.plan, self.executable = resolve_plan(self.network, arr.plan_id)
        # The ticket treats the precisely recorded inputs as the reference;
        # the report-format rounding governs intermediate handoffs and the
        # final readback.  A spec may opt into input-load quantization.
        self.round_inputs = bool(wo.raw.get("round_recorded_inputs_through_format", False))
        self.events: list[dict[str, Any]] = []
        self.handoff_paths: list[str] = []
        self.root_readback: list[F] = []
        self.root_bits: list[int] = []
        self._seq = 0

    # -- report-format save / readback ------------------------------------
    def _save_handoff(self, *, kind: str, mask: int, axes: tuple[str, ...],
                      values: list[F], bits: list[int], coords: list[dict[str, int]],
                      name: str) -> Path:
        self._seq += 1
        payload = {
            "format": HANDOFF_FORMAT_VERSION,
            "kind": kind,
            "work_order_id": self.wo.work_order_id,
            "arrangement_id": self.arr.arr_id,
            "device_id": self.arr.device_id,
            "node_mask": mask,
            "node_axes": list(axes),
            "shape": [self.network.sizes[a] for a in axes],
            "storage_format": self.fmt.format_id,
            "rounding_rule": self.fmt.rule_description,
            "bytes_per_element": self.fmt.bytes_per_element,
            "values": [
                {
                    "index": i,
                    "coordinate": coords[i],
                    "bits_hex": f"0x{bits[i]:0{(self.fmt.bytes_per_element * 2)}x}",
                    "stored_exact": _fj(values[i]),
                    "stored_decimal": float(values[i]),
                }
                for i in range(len(values))
            ],
        }
        path = self.handoff_dir / name
        _write_json_atomic(path, payload)
        self.handoff_paths.append(str(path.relative_to(self.out_dir)))
        return path

    def _readback_handoff(self, path: Path) -> tuple[list[F], list[int]]:
        """Read the report artifact back and decode its bit patterns."""
        payload = json.loads(path.read_text(encoding="utf-8"))
        assert payload["format"] == HANDOFF_FORMAT_VERSION
        assert payload["storage_format"] == self.fmt.format_id
        values, bits = [], []
        for row in payload["values"]:
            b = int(row["bits_hex"], 16)
            decoded = self.fmt.decode(b)
            assert decoded == F(row["stored_exact"]["num"], row["stored_exact"]["den"])
            values.append(decoded)
            bits.append(b)
        return values, bits

    # -- main exact execution ---------------------------------------------
    def run(self) -> dict[str, Any]:
        sizes = self.network.sizes
        plan = self.plan

        # Logical library run: authoritative slot journal + ledger replay.
        lib_result = library_run(self.network, self.executable)
        replay_peak, remaining = ledger_replay(lib_result.journal)
        ledger_ok = (
            replay_peak == lib_result.temporary_peak == plan.peak
            and remaining == {self.network.full: plan.held}
            and lib_result.work == plan.work
        )

        # Seed leaf arrays from the precisely recorded inputs.  By default
        # they stay exact (they are the centralized reference records and
        # are accounted separately); when the work order opts into input
        # quantization they are loaded through the device format and saved
        # as input-load handoff artifacts.
        arrays: dict[int, list[F]] = {}
        input_artifacts = []
        from tensorfrontier.coordinates import indices as tf_indices

        for i, tensor in enumerate(self.operands):
            mask = 1 << i
            exact_values = [F(int(v)) for v in tensor.values]
            if not self.round_inputs:
                arrays[mask] = exact_values
                continue
            rounded, bits, coords = [], [], []
            for ci, coord in enumerate(tf_indices(sizes, tensor.axes)):
                rr = self.fmt.round_exact(exact_values[ci])
                rounded.append(rr.value)
                bits.append(rr.bits)
                coords.append(dict(zip(tensor.axes, coord)))
            path = self._save_handoff(
                kind="input-load", mask=mask, axes=tensor.axes,
                values=rounded, bits=bits, coords=coords, name=f"input_{i}_mask{mask:04b}.json",
            )
            rb_values, rb_bits = self._readback_handoff(path)
            assert rb_values == rounded and rb_bits == bits
            arrays[mask] = rb_values
            input_artifacts.append(str(path.relative_to(self.out_dir)))

        # Postorder binary contraction, mirroring tensorfrontier.execute.run.
        for step_index, step in enumerate(operations(plan), start=1):
            left, right = step.left, step.right
            left_arr = arrays[left.mask]
            right_arr = None if right is None else arrays[right.mask]
            lax, rax = left.axes, (None if right is None else right.axes)
            ls, rs = _strides(sizes, lax), (_strides(sizes, rax) if rax else None)
            domain = set(lax) | (set(rax) if rax else set())
            reduced = tuple(sorted(domain - set(step.axes)))

            from tensorfrontier.coordinates import indices as tf_indices

            out_pre: list[F] = []
            out_coords: list[dict[str, int]] = []
            for coord in tf_indices(sizes, step.axes):
                lookup = dict(zip(step.axes, coord))
                total = F(0)
                for hidden in tf_indices(sizes, reduced):
                    lookup.update(zip(reduced, hidden))
                    ia = sum(lookup[a] * s for a, s in zip(lax, ls))
                    if right_arr is None:
                        total += left_arr[ia]
                    else:
                        ib = sum(lookup[a] * s for a, s in zip(rax, rs))  # type: ignore[arg-type]
                        total += left_arr[ia] * right_arr[ib]
                out_pre.append(total)
                out_coords.append(dict(zip(step.axes, coord)))

            stored_values: list[F] = []
            stored_bits: list[int] = []
            for ci, pre in enumerate(out_pre):
                rr = self.fmt.round_exact(pre)
                stored_values.append(rr.value)
                stored_bits.append(rr.bits)
                self.events.append(
                    {
                        "node_mask": step.mask,
                        "node_axes": list(step.axes),
                        "coordinate_index": ci,
                        "coordinate": out_coords[ci],
                        "pre_round_exact": _fj(pre),
                        "stored_exact": _fj(rr.value),
                        "rounding_delta": _fj(rr.value - pre),
                        "local_grid_step": _fj(rr.grid_step),
                        "rounding_radius": _fj(rr.grid_step / 2),
                        "bits_hex": f"0x{rr.bits:0{(self.fmt.bytes_per_element * 2)}x}",
                        "rounding_changed_value": rr.value != pre,
                    }
                )

            name = f"step_{step_index:02d}_mask{step.mask:04b}.json"
            path = self._save_handoff(
                kind="intermediate" if step.mask != self.network.full else "output",
                mask=step.mask, axes=step.axes, values=stored_values,
                bits=stored_bits, coords=out_coords, name=name,
            )
            readback_values, readback_bits = self._readback_handoff(path)
            assert readback_values == stored_values and readback_bits == stored_bits
            arrays[step.mask] = readback_values
            if step.mask == self.network.full:
                self.root_readback = readback_values
                self.root_bits = readback_bits
                self.root_handoff_path = str(path.relative_to(self.out_dir))
                readback_copy = self.readback_dir / f"{self.arr.arr_id}_output.json"
                shutil.copyfile(path, readback_copy)
                self.output_readback_copy = str(readback_copy.relative_to(self.out_dir))

        # ------------------------------------------------------------------
        # Rigorous rational interval certificate of absolute errors.
        # ------------------------------------------------------------------
        intervals = self._interval_certificate()
        exact_ref = exact_integer_reference(self.operands, self.wo.output_axes)
        coord_rows = coordinate_table(self.network, self.wo.output_axes)

        coordinate_certs = []
        coverage_all = True
        interval_support_all = True
        exact_within_all = True
        for ci, coord in enumerate(coord_rows):
            y = F(exact_ref[ci])
            rb = self.root_readback[ci]
            e_exact = abs(rb - y)
            lo, hi = intervals[ci]
            if lo <= y <= hi:
                e_lo = F(0)
            else:
                e_lo = min(abs(lo - y), abs(hi - y))
            e_hi = max(abs(lo - y), abs(hi - y))
            covered = e_lo <= e_exact <= e_hi
            coverage_all &= covered
            tol = F(str(self.wo.tolerances[ci]))
            interval_supports = e_hi <= tol
            exact_within = e_exact <= tol
            interval_support_all &= interval_supports
            exact_within_all &= exact_within
            coordinate_certs.append(
                {
                    "coordinate_index": ci,
                    "coordinate": coord["coord"],
                    "absolute_tolerance": self.wo.tolerances[ci],
                    "reference_exact": exact_ref[ci],
                    "readback_exact": _fj(rb),
                    "readback_decimal": float(rb),
                    "root_bits_hex": f"0x{self.root_bits[ci]:0{(self.fmt.bytes_per_element * 2)}x}",
                    "actual_abs_error_exact": _fj(e_exact),
                    "actual_abs_error_decimal": float(e_exact),
                    "certified_value_envelope": {"lo": _fj(lo), "hi": _fj(hi)},
                    "certified_error_interval": {"lo": _fj(e_lo), "hi": _fj(e_hi)},
                    "certified_interval_decimal": [float(e_lo), float(e_hi)],
                    "interval_covers_actual_error": covered,
                    "interval_upper_within_tolerance": interval_supports,
                    "exact_error_within_tolerance": exact_within,
                }
            )

        # ------------------------------------------------------------------
        # Byte residency timeline from the library journal.
        # ------------------------------------------------------------------
        width = self.fmt.bytes_per_element
        live_slots: dict[int, int] = {}
        byte_timeline = []
        byte_peak = 0
        peak_composition: list[dict[str, Any]] = []
        peak_event_index = -1
        for ei, row in enumerate(lib_result.journal):
            event, mask, slots, total = row
            if event == "claim":
                live_slots[mask] = slots
            elif event == "release":
                del live_slots[mask]
            else:
                raise ValueError(f"unknown journal event {event}")
            buffers = [
                {"node_mask": m, "logical_slots": s, "bytes": s * width}
                for m, s in sorted(live_slots.items())
            ]
            bytes_total = sum(b["bytes"] for b in buffers)
            assert sum(b["logical_slots"] for b in buffers) == total
            byte_timeline.append(
                {
                    "event_index": ei,
                    "event": event,
                    "node_mask": mask,
                    "charged_slots": slots,
                    "journal_live_slots_total": total,
                    "live_buffers": buffers,
                    "resident_bytes_total": bytes_total,
                }
            )
            if bytes_total > byte_peak:
                byte_peak = bytes_total
                peak_composition = buffers
                peak_event_index = ei

        input_breakdown = [
            {"operand_index": i, "axes": list(t.axes), "slots": len(t.values),
             "bytes_in_format": len(t.values) * width}
            for i, t in enumerate(self.operands)
        ]
        input_slots = lib_result.input_slots
        input_bytes = input_slots * width
        capacity_ok = byte_peak <= self.arr.byte_quota

        # ------------------------------------------------------------------
        # Status / receipt.
        # ------------------------------------------------------------------
        if not ledger_ok:
            status = "certification_error"
            reason = "logical ledger replay mismatch"
        elif not capacity_ok:
            status = "capacity_exceeded"
            reason = (
                f"byte peak {byte_peak} B (format {self.fmt.format_id}, {width} B/elem, "
                f"logical peak {replay_peak} slots) exceeds arrangement quota "
                f"{self.arr.byte_quota} B at journal event {peak_event_index}"
            )
        elif coverage_all and interval_support_all:
            status = "qualified"
            reason = "resident bytes within quota and every certified error interval upper bound is within its coordinate limit"
        else:
            status = "precision_exceeded"
            bad = [
                c["coordinate_index"]
                for c in coordinate_certs
                if not c["interval_upper_within_tolerance"]
            ]
            status = "precision_exceeded"
            reason = f"fitting arrangement but certified interval exceeds tolerance at coordinates {bad}"

        struct_selfcheck = selfcheck_ieee_against_struct(trials=4000) if self.fmt.family == "ieee" and self.fmt.ebits in (5, 8) else []

        receipt = {
            "receipt_version": CERT_RECEIPT_VERSION,
            "work_order_id": self.wo.work_order_id,
            "arrangement_id": self.arr.arr_id,
            "device_id": self.arr.device_id,
            "format": {
                "format_id": self.fmt.format_id,
                "family": self.fmt.family,
                "bytes_per_element": width,
                "rounding_rule": self.fmt.rule_description,
                "ieee_ebits": self.fmt.ebits,
                "ieee_mbits": self.fmt.mbits,
            },
            "plan": {
                "plan_id": self.arr.plan_id,
                "sexpr": tree_sexpr(plan),
                "signature": tree_signature(plan),
                "logical_peak_slots": plan.peak,
                "work": plan.work,
                "root_held_slots": plan.held,
            },
            "reference": {
                "source": "exact integer enumeration of recorded tensorfrontier.demo.example inputs; cross-checked with tensorfrontier.reference.evaluate",
                "output_axes": list(self.wo.output_axes),
                "values": exact_ref,
            },
            "logical_ledger": {
                "temporary_peak_slots": lib_result.temporary_peak,
                "replay_peak_slots": replay_peak,
                "tree_peak_slots": plan.peak,
                "final_live": {str(k): v for k, v in remaining.items()},
                "input_slots_separate": input_slots,
                "journal": [list(row) for row in lib_result.journal],
                "ledger_consistent": ledger_ok,
            },
            "byte_residency": {
                "quota_bytes": self.arr.byte_quota,
                "byte_peak": byte_peak,
                "capacity_ok": capacity_ok,
                "peak_event_index": peak_event_index,
                "peak_coexistence_buffers": peak_composition,
                "timeline": byte_timeline,
                "inputs_listed_separately": {
                    "input_slots_total": input_slots,
                    "input_bytes_in_format": input_bytes,
                    "breakdown": input_breakdown,
                    "note": "original externally owned inputs are excluded from the intermediate residency quota per work-order rule",
                },
            },
            "handoff_report_format": HANDOFF_FORMAT_VERSION,
            "handoff_artifacts": self.handoff_paths + input_artifacts,
            "output_readback_artifact": getattr(self, "root_handoff_path", None),
            "output_readback_copy": getattr(self, "output_readback_copy", None),
            "rounding_events": self.events,
            "coordinate_certificates": coordinate_certs,
            "certificate_checks": {
                "all_intervals_cover_exact_error": coverage_all,
                "all_interval_uppers_within_tolerance": interval_support_all,
                "all_exact_errors_within_tolerance": exact_within_all,
                "ieee_rounder_struct_crosscheck": struct_selfcheck,
            },
            "status": status,
            "reason": reason,
        }
        return receipt

    # -- rigorous rational interval propagation ---------------------------
    def _interval_certificate(self) -> list[tuple[F, F]]:
        """Propagate public rounding envelopes through the exact tree.

        Each stored scalar is represented by a rational interval enclosing
        the values it can take when upstream rounding errors stay within the
        format's local rounding radius.  Interval addition/multiplication use
        exact Fraction endpoints, so the root envelope rigorously contains
        the measured readback.
        """
        sizes = self.network.sizes
        width_fmt = self.fmt
        # point-event radii keyed by (mask, coordinate index)
        radius_map = {
            (e["node_mask"], e["coordinate_index"]): F(e["rounding_radius"]["num"], e["rounding_radius"]["den"])
            for e in self.events
        }

        intervals: dict[int, list[tuple[F, F]]] = {}
        from tensorfrontier.coordinates import indices as tf_indices

        for i, tensor in enumerate(self.operands):
            mask = 1 << i
            arr = []
            for v in tensor.values:
                x = F(int(v))
                if self.round_inputs:
                    rho = width_fmt.rounding_radius(x)
                    arr.append((x - rho, x + rho))
                else:
                    # Precise records are exact leaf values in the certificate.
                    arr.append((x, x))
            intervals[mask] = arr

        for step in operations(self.plan):
            left, right = step.left, step.right
            la = intervals[left.mask]
            ra = None if right is None else intervals[right.mask]
            lax, rax = left.axes, (None if right is None else right.axes)
            ls, rs = _strides(sizes, lax), (_strides(sizes, rax) if rax else None)
            domain = set(lax) | (set(rax) if rax else set())
            reduced = tuple(sorted(domain - set(step.axes)))
            pre_intervals: list[tuple[F, F]] = []
            for coord in tf_indices(sizes, step.axes):
                lookup = dict(zip(step.axes, coord))
                acc_lo, acc_hi = F(0), F(0)
                for hidden in tf_indices(sizes, reduced):
                    lookup.update(zip(reduced, hidden))
                    ia = sum(lookup[a] * s for a, s in zip(lax, ls))
                    al, ah = la[ia]
                    if ra is None:
                        tl, th = al, ah
                    else:
                        ib = sum(lookup[a] * s for a, s in zip(rax, rs))  # type: ignore[arg-type]
                        bl, bh = ra[ib]
                        products = (al * bl, al * bh, ah * bl, ah * bh)
                        tl, th = min(products), max(products)
                    acc_lo += tl
                    acc_hi += th
                pre_intervals.append((acc_lo, acc_hi))

            stored_intervals = []
            for ci, (lo, hi) in enumerate(pre_intervals):
                rho = radius_map[(step.mask, ci)]
                stored_intervals.append((lo - rho, hi + rho))
            intervals[step.mask] = stored_intervals

        return intervals[self.network.full]


def certify_arrangement(wo: WorkOrder, arr: Arrangement, out_dir: str | Path) -> dict[str, Any]:
    out_dir = Path(out_dir)
    execution = DeviceExecution(wo, arr, out_dir)
    receipt = execution.run()
    receipts_dir = out_dir / "receipts"
    receipts_dir.mkdir(parents=True, exist_ok=True)
    path = receipts_dir / f"{arr.arr_id}.json"
    _write_json_atomic(path, receipt)
    receipt["_receipt_path"] = str(path)
    return receipt
