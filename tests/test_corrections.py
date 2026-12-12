"""Independent checks for the additive correction delivery subsystem.

Run from the project root::

    python3 -m unittest discover -s tests -v

The suite is stdlib-only and also runs under pytest.  Worker-backed cases spawn
the isolated acceptance worker exactly as the production entry point does.
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

WORKSPACE = Path(__file__).resolve().parent.parent
if str(WORKSPACE) not in sys.path:
    sys.path.insert(0, str(WORKSPACE))

from tensorfrontier import correction as correction_alias  # noqa: E402
from tensorfrontier import redelivery as redelivery_alias  # noqa: E402
from tensorfrontier.corrections import (  # noqa: E402
    ARCHIVE_FORMAT,
    DEFAULT_REL_TOL,
    ArchiveFormatError,
    ArchiveReceiver,
    BatchReport,
    CorrectionReceipt,
    HandoverArchive,
    MandatorySingleInputLoad,
    OrderStatus,
    ReceiptLedger,
    WorkOrder,
    aggregate_corrections,
    apply_corrections,
    change_record,
    encode_archive,
    geometry_from_tensors,
    is_pending_version,
    maximum_relative_error,
    numeric_close,
    process_batch,
    process_order,
    receive_archive_bytes,
    source_digest,
    values_match,
    verify_source_digests,
)
from tensorfrontier.correction_scenario import (  # noqa: E402
    GENEROUS_WORKER_RSS_CAP,
    TIGHT_WORKER_RSS_CAP,
    WO1_ARCHIVE_CAP,
    WO1_WORKER_RSS_CAP,
    mandatory_network,
    nonlinear_network,
    explicit_nonlinear,
)
from tensorfrontier.network import compile  # noqa: E402
from tensorfrontier.reference import evaluate as reference_evaluate  # noqa: E402
from tensorfrontier.tensor import Tensor  # noqa: E402

GEN_ARCH_CAP = 8192
GEN_RSS_CAP = GENEROUS_WORKER_RSS_CAP


def receipt(
    rid: str,
    order: str,
    input_id: str,
    coordinate,
    delta: float,
    version=None,
    station="station-test",
) -> CorrectionReceipt:
    return CorrectionReceipt(
        receipt_id=rid,
        station=station,
        order_id=order,
        input_id=input_id,
        coordinate=tuple(coordinate),
        delta=delta,
        version=version,
    )


def order_for(
    order_id: str,
    fixture,
    allowed,
    *,
    archive_cap=GEN_ARCH_CAP,
    rss_cap=GEN_RSS_CAP,
    target_version="v1",
    ndigits=6,
    mandatory=None,
) -> WorkOrder:
    return WorkOrder(
        order_id=order_id,
        handover=fixture.handover,
        allowed=allowed,
        archive_byte_limit=archive_cap,
        worker_rss_limit=rss_cap,
        target_version=target_version,
        publish_ndigits=ndigits,
        mandatory_load=mandatory,
    )


class ArchiveByteContractTests(unittest.TestCase):
    def test_encoding_is_deterministic_and_tagged(self):
        fx = mandatory_network()
        wo = order_for("WO-A", fx, {"F": frozenset({(0, 0)})})
        rs = (receipt("R1", "WO-A", "F", (0, 0), 0.5),)
        raw_a = encode_archive(wo, rs)
        raw_b = encode_archive(wo, (receipt("R1", "WO-A", "F", (0, 0), 0.5),))
        self.assertEqual(raw_a, raw_b)
        envelope = json.loads(raw_a)
        self.assertEqual(envelope["format"], ARCHIVE_FORMAT)
        self.assertEqual(envelope["order_id"], "WO-A")
        self.assertEqual(envelope["handover_digest"], fx.handover.digest())

    def test_receiver_counts_bytes_actually_received(self):
        fx = mandatory_network()
        wo = order_for("WO-B", fx, {"F": frozenset({(0, 0)})})
        raw = encode_archive(wo, (receipt("R1", "WO-B", "F", (0, 0), 0.25),))
        received = receive_archive_bytes(raw)
        self.assertEqual(received.received_bytes, len(raw))
        self.assertEqual(received.received_bytes, len(received.raw))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "archive.json"
            path.write_bytes(raw)
            via_file = ArchiveReceiver().receive_path(path)
            self.assertEqual(via_file.received_bytes, path.stat().st_size)
            self.assertEqual(via_file.received_bytes, len(raw))
            self.assertEqual(via_file.receipts[0].delta, 0.25)

    def test_archive_never_contains_full_input_payload(self):
        fx = mandatory_network()
        wo = order_for("WO-C", fx, {"F": frozenset({(0, 0), (1, 1)})})
        raw = encode_archive(
            wo,
            (
                receipt("R1", "WO-C", "F", (0, 0), 0.1),
                receipt("R2", "WO-C", "F", (1, 1), -0.2),
            ),
        )
        envelope = json.loads(raw)
        # The schema is delta-only: no dense values channel exists.
        self.assertNotIn("values", raw.decode("utf-8"))
        self.assertEqual(set(envelope.keys()),
                         {"format", "order_id", "base_version", "target_version",
                          "handover_digest", "receipts"})
        for item in envelope["receipts"]:
            self.assertEqual(set(item.keys()),
                             {"receipt_id", "station", "order_id", "input_id",
                              "coordinate", "delta", "version"})
        # The archive text must not embed the complete source tuple.
        for source in fx.sources:
            for value in source.values:
                self.assertNotIn(repr(value), raw.decode("utf-8").replace(" ", ""))

    def test_malformed_archive_rejected(self):
        receiver = ArchiveReceiver()
        with self.assertRaises(ArchiveFormatError):
            receiver.receive(b"not json at all")
        with self.assertRaises(ArchiveFormatError):
            receiver.receive(json.dumps({"format": "wrong/1"}).encode())
        with self.assertRaises(ArchiveFormatError):
            receiver.receive(json.dumps(
                {"format": ARCHIVE_FORMAT, "receipts": []}).encode())

    def test_compatibility_aliases_expose_public_api(self):
        for module in (correction_alias, redelivery_alias):
            self.assertIs(module.WorkOrder, WorkOrder)
            self.assertIs(module.CorrectionReceipt, CorrectionReceipt)
            self.assertIs(module.process_order, process_order)


class WorkOrderAllowlistTests(unittest.TestCase):
    def test_registered_coordinates_must_be_in_bounds(self):
        fx = mandatory_network()
        with self.assertRaises(Exception):
            WorkOrder(
                "WO-BAD", fx.handover,
                {"F": frozenset({(9, 9)})},
                GEN_ARCH_CAP, GEN_RSS_CAP,
            )

    def test_mandatory_load_quota_must_match_order(self):
        fx = mandatory_network()
        load = MandatorySingleInputLoad(
            input_id="F", coordinates=((0, 0),), receipt_count=1,
            archive_byte_limit=WO1_ARCHIVE_CAP,
            worker_rss_limit=WO1_WORKER_RSS_CAP,
        )
        wo = WorkOrder(
            "WO-001", fx.handover, {"F": frozenset({(0, 0)})},
            WO1_ARCHIVE_CAP, WO1_WORKER_RSS_CAP, mandatory_load=load,
        )
        self.assertEqual(wo.mandatory_load.coordinates, ((0, 0),))
        with self.assertRaises(Exception):
            MandatorySingleInputLoad(
                input_id="F", coordinates=((0, 0),), receipt_count=1,
                archive_byte_limit=0, worker_rss_limit=2,
            )
        # The declared mandatory load quotas must agree with the work order caps.
        mismatched = MandatorySingleInputLoad(
            input_id="F", coordinates=((0, 0),), receipt_count=1,
            archive_byte_limit=WO1_ARCHIVE_CAP,
            worker_rss_limit=WO1_WORKER_RSS_CAP,
        )
        with self.assertRaises(Exception):
            WorkOrder(
                "WO-001", fx.handover, {"F": frozenset({(0, 0)})},
                WO1_ARCHIVE_CAP + 1, WO1_WORKER_RSS_CAP, mandatory_load=mismatched,
            )

    def test_off_registered_coordinate_is_rejected(self):
        fx = mandatory_network()
        # Only (0,0) registered; receipt targets (1,1).
        wo = order_for("WO-ALLOW", fx, {"F": frozenset({(0, 0)})})
        raw = encode_archive(wo, (receipt("R1", "WO-ALLOW", "F", (1, 1), 0.5),))
        rep = process_order(wo, raw, sources=fx.sources, run_worker=False)
        self.assertEqual(rep.status, OrderStatus.REJECTED)
        self.assertEqual(rep.delivery, None)
        self.assertTrue(any(i.code == "coordinate_not_registered" for i in rep.rejected))

    def test_unknown_input_rejected(self):
        fx = mandatory_network()
        wo = order_for("WO-UNK", fx, {"F": frozenset({(0, 0)})})
        # WorkOrder allowlist cannot name unknown inputs, so craft the envelope
        # directly with a receipt targeting a ghost input.
        r = receipt("R1", "WO-UNK", "GHOST", (0,), 0.5)
        raw = encode_archive(wo, (r,))
        # encode_archive does not validate receipt geometry; processing must.
        rep = process_order(wo, raw, sources=fx.sources, run_worker=False)
        self.assertEqual(rep.status, OrderStatus.REJECTED)
        self.assertTrue(any(i.code == "unknown_input" for i in rep.rejected))

    def test_source_digest_binding_detects_tampered_batch(self):
        fx = mandatory_network()
        tampered = (Tensor(("s", "f"), (2, 2), (1.0, 2.0, 3.0, 999.0)),)
        mismatches = verify_source_digests(fx.handover, tampered)
        self.assertEqual(mismatches, ["F"])
        wo = order_for("WO-TAMPER", fx, {"F": frozenset({(1, 1)})})
        raw = encode_archive(wo, (receipt("R1", "WO-TAMPER", "F", (1, 1), 1e-9),))
        rep = process_order(wo, raw, sources=tampered, run_worker=False)
        self.assertEqual(rep.status, OrderStatus.SOURCE_MISMATCH)
        self.assertFalse(rep.sources_verified)
        self.assertEqual(rep.delivery, None)


class AggregationLedgerTests(unittest.TestCase):
    def test_different_stations_same_coordinate_sum(self):
        rs = (
            receipt("R-X", "WO-SUM", "F", (0, 0), 0.2, station="station-x"),
            receipt("R-Y", "WO-SUM", "F", (0, 0), 0.3, station="station-y"),
        )
        eff = aggregate_corrections(rs)
        self.assertAlmostEqual(eff[("F", (0, 0))], 0.5, places=15)

    def test_ledger_resend_and_conflict(self):
        ledger = ReceiptLedger()
        r1 = receipt("R-DUP", "WO-L", "F", (0, 0), 0.1)
        r1_same = receipt("R-DUP", "WO-L", "F", (0, 0), 0.1)
        r1_changed = receipt("R-DUP", "WO-L", "F", (0, 0), 0.2)
        self.assertEqual(ledger.observe(r1), "new")
        self.assertEqual(ledger.observe(r1_same), "duplicate")
        self.assertEqual(ledger.observe(r1_changed), "conflict")
        self.assertTrue(ledger.is_conflicted("R-DUP"))

    def test_apply_corrections_updates_exact_coordinate(self):
        fx = mandatory_network()
        eff = {("F", (0, 0)): 0.5, ("F", (1, 1)): -1.0}
        corrected = apply_corrections(fx.sources, fx.geometry, eff)
        self.assertEqual(corrected[0].values, (1.5, 2.0, 3.0, 3.0))
        # Original source tensor is immutable and untouched.
        self.assertEqual(fx.sources[0].values, (1.0, 2.0, 3.0, 4.0))

    def test_pending_version_tokens(self):
        for version in (None, "", "pending", "PENDING", "tbd", "待定"):
            self.assertTrue(is_pending_version(version), version)
        self.assertFalse(is_pending_version("v1"))


class MandatoryOrderEndToEndTests(unittest.TestCase):
    def test_wo001_small_single_input_delivers_within_quota(self):
        fx = mandatory_network()
        load = MandatorySingleInputLoad(
            input_id="F", coordinates=((0, 0),), receipt_count=1,
            archive_byte_limit=WO1_ARCHIVE_CAP,
            worker_rss_limit=WO1_WORKER_RSS_CAP,
        )
        wo = WorkOrder(
            "WO-001", fx.handover, {"F": frozenset({(0, 0)})},
            WO1_ARCHIVE_CAP, WO1_WORKER_RSS_CAP,
            publish_ndigits=6, mandatory_load=load,
        )
        raw = encode_archive(
            wo, (receipt("R-WO1-001", "WO-001", "F", (0, 0), 0.5, "v1"),)
        )
        ledger = ReceiptLedger()
        rep = process_order(wo, raw, sources=fx.sources, ledger=ledger)
        self.assertEqual(rep.status, OrderStatus.DELIVERED)
        self.assertTrue(rep.deliverable)
        d = rep.delivery
        self.assertIsNotNone(d)
        self.assertEqual(d.output_axes, ("s",))
        self.assertEqual(d.new_values, (3.5, 7.0))
        self.assertEqual(d.old_values, (3.0, 7.0))
        self.assertEqual(d.changes, (0.5, 0.0))
        self.assertTrue(d.numeric_verified)
        self.assertLessEqual(d.archive_bytes, WO1_ARCHIVE_CAP)
        self.assertEqual(d.archive_bytes, len(raw))
        self.assertGreater(d.worker_peak_rss_bytes, 0)
        self.assertLessEqual(d.worker_peak_rss_bytes, WO1_WORKER_RSS_CAP)
        self.assertEqual(d.applied_receipt_ids, ("R-WO1-001",))
        self.assertEqual(rep.counts["applicable"], 1)

        # A genuine resend of the identical archive is counted once.
        rep_again = process_order(wo, raw, sources=fx.sources, ledger=ledger)
        self.assertEqual(rep_again.status, OrderStatus.DUPLICATE_ONLY)
        self.assertIsNone(rep_again.delivery)
        self.assertEqual(rep_again.counts["duplicates"], 1)

    def test_inline_resend_inside_one_archive_counts_once(self):
        fx = mandatory_network()
        wo = order_for("WO-RESEND", fx, {"F": frozenset({(0, 0)})})
        r = receipt("R-1", "WO-RESEND", "F", (0, 0), 0.5, "v1")
        raw = encode_archive(wo, (r, receipt("R-1", "WO-RESEND", "F", (0, 0), 0.5, "v1")))
        rep = process_order(wo, raw, sources=fx.sources)
        self.assertEqual(rep.status, OrderStatus.DELIVERED)
        self.assertEqual(rep.counts["applicable"], 1)
        self.assertEqual(rep.counts["duplicates"], 1)
        self.assertEqual(rep.delivery.changes, (0.5, 0.0))
        self.assertEqual(rep.delivery.resend_count, 1)


class TwoDistributionNonlinearTests(unittest.TestCase):
    def _distributions(self, workdir=None):
        fx = nonlinear_network()
        r_a = receipt("R-N2-A", "WO-002T", "A", (0, 0), 1.0, "v1", station="station-a")
        r_b = receipt("R-N2-B", "WO-002T", "B", (0,), 1.0, "v1", station="station-b")
        wo_t = order_for(
            "WO-002T", fx,
            {"A": frozenset({(0, 0)}), "B": frozenset({(0,)})}, ndigits=9,
        )
        raw_t = encode_archive(wo_t, (r_a, r_b))
        batch_t = process_batch(
            "DIST-TOGETHER", [(wo_t, raw_t)], sources=fx.sources, workdir=workdir
        )

        r_a2 = receipt("R-N2-A", "WO-002A", "A", (0, 0), 1.0, "v1", station="station-a")
        r_b2 = receipt("R-N2-B", "WO-002B", "B", (0,), 1.0, "v1", station="station-b")
        wo_a = order_for("WO-002A", fx, {"A": frozenset({(0, 0)})}, ndigits=9)
        wo_b = order_for("WO-002B", fx, {"B": frozenset({(0,)})}, ndigits=9)
        batch_s = process_batch(
            "DIST-SPLIT",
            [(wo_a, encode_archive(wo_a, (r_a2,))),
             (wo_b, encode_archive(wo_b, (r_b2,)))],
            sources=fx.sources,
            workdir=workdir,
        )
        return fx, batch_t, batch_s

    def test_two_distributions_converge_on_same_centralized_result(self):
        fx, batch_t, batch_s = self._distributions()
        self.assertIsInstance(batch_t, BatchReport)
        ct, cs = batch_t.centralized, batch_s.centralized
        self.assertIsNotNone(ct)
        self.assertIsNotNone(cs)
        hand_joint = explicit_nonlinear(fx.sources[0], fx.sources[1], d_a00=1.0, d_b0=1.0)
        self.assertEqual(hand_joint, (222.0, 433.0))
        self.assertEqual(ct.new_values, (222.0, 433.0))
        self.assertEqual(cs.new_values, (222.0, 433.0))
        self.assertEqual(ct.changes, cs.changes, (12.0, 3.0))
        self.assertTrue(ct.numeric_verified and cs.numeric_verified)
        self.assertLessEqual(ct.worker_peak_rss_bytes, GEN_RSS_CAP)
        self.assertLessEqual(cs.worker_peak_rss_bytes, GEN_RSS_CAP)

    def test_joint_change_differs_from_sum_of_separate_changes(self):
        _fx, batch_t, batch_s = self._distributions()
        da = batch_s.report("WO-002A").delivery
        db = batch_s.report("WO-002B").delivery
        self.assertEqual(da.new_values, (220.0, 430.0))
        self.assertEqual(da.changes, (10.0, 0.0))
        self.assertEqual(db.new_values, (211.0, 433.0))
        self.assertEqual(db.changes, (1.0, 3.0))
        sum_separate = tuple(a + b for a, b in zip(da.changes, db.changes))
        joint = batch_s.centralized.changes
        self.assertEqual(sum_separate, (11.0, 3.0))
        self.assertNotEqual(joint, sum_separate)
        cross = joint[0] - sum_separate[0]
        self.assertAlmostEqual(cross, 1.0, places=12)  # delta_A * delta_B

    def test_multi_axis_output_arrangement_preserved(self):
        # A(sample, f) * W(f, score) -> output (sample, score), row-major order.
        a = Tensor(("sample", "f"), (2, 2), (1.0, 2.0, 3.0, 4.0))
        w = Tensor(("f", "score"), (2, 2), (10.0, 100.0, 20.0, 200.0))
        geo = geometry_from_tensors((a, w), ("sample", "score"), ("A", "W"))
        net = compile((a, w), ("sample", "score"))
        old = reference_evaluate(net)
        ho = HandoverArchive("v0", "BATCH-AXIS", geo, old.values,
                             (source_digest(a), source_digest(w)))
        fx = type("FX", (), {"handover": ho, "sources": (a, w), "geometry": geo})()
        # Correct A[sample=0,f=0] by +1 and W[f=0,score=1] by +1.
        wo = WorkOrder("WO-AXIS", ho, {
            "A": frozenset({(0, 0)}),
            "W": frozenset({(0, 1)}),
        }, GEN_ARCH_CAP, GEN_RSS_CAP, publish_ndigits=9)
        rs = (
            receipt("R-AX-A", "WO-AXIS", "A", (0, 0), 1.0, "v1"),
            receipt("R-AX-W", "WO-AXIS", "W", (0, 1), 1.0, "v1"),
        )
        rep = process_order(wo, encode_archive(wo, rs), sources=(a, w))
        self.assertEqual(rep.status, OrderStatus.DELIVERED)
        d = rep.delivery
        self.assertEqual(d.output_axes, ("sample", "score"))
        self.assertEqual(d.output_shape, (2, 2))
        # Explicit oracle in the declared output coordinate order:
        # coordinates iterate sample then score: (0,0),(0,1),(1,0),(1,1).
        # y[s,t] = sum_f A[s,f]*W[f,t]
        a2 = list(a.values); w2 = list(w.values)
        a2[0] += 1.0          # A[0,0]
        w2[1] += 1.0          # W[f=0, score=1] flat index f*2+score = 1
        expected = (
            a2[0] * w2[0] + a2[1] * w2[2],          # sample0 score0: 2*10+2*20=60
            a2[0] * w2[1] + a2[1] * w2[3],          # sample0 score1: 2*101+2*200=602
            a2[2] * w2[0] + a2[3] * w2[2],          # sample1 score0: 3*10+4*20=110
            a2[2] * w2[1] + a2[3] * w2[3],          # sample1 score1: 3*101+4*200=1103
        )
        self.assertEqual(d.new_values, expected)
        self.assertTrue(d.numeric_verified)


class OverLimitReportTests(unittest.TestCase):
    def test_archive_over_limit_has_evidence_and_blocks_delivery(self):
        fx = mandatory_network()
        wo = order_for(
            "WO-003", fx, {"F": frozenset({(0, 0), (1, 1)})},
            archive_cap=128,
        )
        raw = encode_archive(wo, (
            receipt("R-OL-1", "WO-003", "F", (0, 0), 0.1),
            receipt("R-OL-2", "WO-003", "F", (1, 1), 0.2),
        ))
        rep = process_order(wo, raw, sources=fx.sources)
        self.assertEqual(rep.status, OrderStatus.ARCHIVE_OVER_LIMIT)
        self.assertFalse(rep.deliverable)
        ev = rep.archive_overrun
        self.assertIsNotNone(ev)
        self.assertEqual(ev.kind, "archive_bytes")
        self.assertEqual(ev.measured, len(raw))
        self.assertGreater(ev.measured, ev.limit)
        self.assertEqual(ev.excess, ev.measured - ev.limit)
        self.assertIn(str(ev.measured), ev.basis)
        self.assertIsNone(rep.delivery)
        self.assertIsNone(rep.resident_overrun)

    def test_worker_resident_over_limit_reported_separately_with_evidence(self):
        fx = mandatory_network()
        wo = order_for(
            "WO-004", fx, {"F": frozenset({(0, 1)})},
            archive_cap=GEN_ARCH_CAP, rss_cap=TIGHT_WORKER_RSS_CAP,
        )
        raw = encode_archive(
            wo, (receipt("R-RSS-1", "WO-004", "F", (0, 1), 0.25, "v1"),)
        )
        rep = process_order(wo, raw, sources=fx.sources)
        self.assertEqual(rep.status, OrderStatus.RESIDENT_OVER_LIMIT)
        self.assertFalse(rep.deliverable)
        ev = rep.resident_overrun
        self.assertIsNotNone(ev)
        self.assertEqual(ev.kind, "worker_resident_bytes")
        self.assertGreater(ev.measured, TIGHT_WORKER_RSS_CAP)
        self.assertEqual(ev.excess, ev.measured - ev.limit)
        self.assertIn("VmHWM", ev.basis)  # watermark source named in basis
        self.assertIsNone(rep.archive_overrun)
        # The independently computed values remain available as checkable evidence.
        self.assertIsNotNone(rep.delivery)
        self.assertEqual(rep.delivery.new_values, (3.25, 7.0))
        self.assertTrue(rep.delivery.numeric_verified)


class PendingConflictClassificationTests(unittest.TestCase):
    def test_pending_edition_listed_separately_not_zero_change(self):
        fx = mandatory_network()
        wo = order_for(
            "WO-005", fx, {"F": frozenset({(0, 0), (1, 0)})}
        )
        raw = encode_archive(wo, (
            receipt("R-P1", "WO-005", "F", (0, 0), 0.1, None),
            receipt("R-P2", "WO-005", "F", (1, 0), 0.2, "pending"),
        ))
        rep = process_order(wo, raw, sources=fx.sources, run_worker=False)
        self.assertEqual(rep.status, OrderStatus.UNCONFIRMED)
        self.assertFalse(rep.deliverable)
        self.assertEqual(len(rep.pending), 2)
        self.assertTrue(all(i.code == "pending_version" for i in rep.pending))
        self.assertIsNone(rep.delivery)
        self.assertEqual(rep.applicable, ())

    def test_same_version_conflict_reported_and_excluded(self):
        fx = mandatory_network()
        wo = order_for("WO-006", fx, {"F": frozenset({(0, 0)})})
        raw = encode_archive(wo, (
            receipt("R-C", "WO-006", "F", (0, 0), 0.1),
            receipt("R-C", "WO-006", "F", (0, 0), 0.2),
        ))
        rep = process_order(wo, raw, sources=fx.sources, run_worker=False)
        self.assertEqual(rep.status, OrderStatus.CONFLICT)
        self.assertTrue(any(i.code == "same_version_receipt_conflict" for i in rep.conflicts))
        self.assertIsNone(rep.delivery)
        self.assertEqual(rep.applicable, ())

    def test_concrete_other_version_is_conflict(self):
        fx = mandatory_network()
        wo = order_for("WO-VER", fx, {"F": frozenset({(0, 0)})}, target_version="v1")
        raw = encode_archive(
            wo, (receipt("R-V", "WO-VER", "F", (0, 0), 0.1, "v2"),)
        )
        rep = process_order(wo, raw, sources=fx.sources, run_worker=False)
        self.assertEqual(rep.status, OrderStatus.CONFLICT)
        self.assertTrue(any(i.code == "version_edition_mismatch" for i in rep.conflicts))

    def test_valid_subset_delivers_while_pending_items_stay_listed(self):
        fx = mandatory_network()
        wo = order_for("WO-MIX", fx, {"F": frozenset({(0, 0), (1, 0)})})
        raw = encode_archive(wo, (
            receipt("R-OK", "WO-MIX", "F", (0, 0), 0.5, "v1"),
            receipt("R-PEND", "WO-MIX", "F", (1, 0), 0.5, "待定"),
        ))
        rep = process_order(wo, raw, sources=fx.sources)
        self.assertEqual(rep.status, OrderStatus.DELIVERED)
        self.assertTrue(rep.deliverable)
        self.assertEqual(len(rep.pending), 1)
        self.assertEqual(rep.delivery.changes, (0.5, 0.0))
        self.assertEqual(rep.counts["applicable"], 1)


class NumericContractTests(unittest.TestCase):
    def test_tiny_grid_exact_change_keeps_sign_when_rounding_matches(self):
        ndigits = 6
        tiny = 2.0 ** -30
        up = change_record((1,), 7.0, 7.0 + tiny, ndigits)
        down = change_record((1,), 7.0, 7.0 - tiny, ndigits)
        self.assertTrue(up.rounded_equal and up.change_preserved)
        self.assertTrue(down.rounded_equal and down.change_preserved)
        self.assertGreater(up.change, 0.0)
        self.assertLess(down.change, 0.0)
        self.assertTrue(numeric_close(up.change, tiny, 1e-9))
        self.assertTrue(numeric_close(down.change, -tiny, 1e-9))

    def test_decimal_tiny_change_matches_independent_worker_oracle(self):
        # Decimal delta whose addition is quantized on the input grid; the
        # delivered change must still agree with the independent recomputation.
        from tensorfrontier.corrections import build_worker_job, run_acceptance_worker

        fx = mandatory_network()
        wo = order_for("WO-TINY", fx, {"F": frozenset({(1, 1)})}, ndigits=6)
        tiny = 1e-10
        r = receipt("R-TINY", "WO-TINY", "F", (1, 1), tiny, "v1")
        raw = encode_archive(wo, (r,))
        rep = process_order(wo, raw, sources=fx.sources)
        self.assertEqual(rep.status, OrderStatus.DELIVERED)
        d = rep.delivery
        rec = d.change_records[1]
        self.assertTrue(rec.rounded_equal)
        self.assertTrue(rec.change_preserved)
        self.assertNotEqual(rec.change, 0.0)
        self.assertGreater(rec.change, 0.0)
        self.assertTrue(d.numeric_verified)
        # Direct independent worker verdict agrees at the 1e-9 contract.
        verdict = run_acceptance_worker(build_worker_job(wo, fx.sources, (r,)))
        self.assertTrue(values_match(d.new_values, verdict["new_values"]))
        self.assertTrue(values_match(d.changes, verdict["changes"]))
        self.assertLess(maximum_relative_error(d.new_values, verdict["new_values"]), 1e-9)

    def test_subnormal_change_allows_one_minimum_spacing_end_to_end(self):
        tiny = 5e-324  # smallest positive subnormal = one minimum float spacing
        x = Tensor(("x",), (1,), (0.0,))
        geo = geometry_from_tensors((x,), ("x",), ("X",))
        old = reference_evaluate(compile((x,), ("x",)))
        ho = HandoverArchive("v0", "BATCH-SUBNORMAL", geo, old.values,
                             (source_digest(x),))
        fx = type("FX", (), {"handover": ho, "sources": (x,)})()
        wo = order_for("WO-SUB", fx, {"X": frozenset({(0,)})}, ndigits=10)
        raw = encode_archive(
            wo, (receipt("R-SUB", "WO-SUB", "X", (0,), tiny, "v1"),)
        )
        rep = process_order(wo, raw, sources=fx.sources)
        self.assertEqual(rep.status, OrderStatus.DELIVERED, rep.worker_error)
        d = rep.delivery
        self.assertEqual(d.new_values[0], tiny)
        self.assertEqual(d.changes[0], tiny)
        self.assertTrue(d.numeric_verified)
        one_ulp = math.ulp(0.0)
        self.assertEqual(one_ulp, 5e-324)
        self.assertTrue(numeric_close(math.nextafter(tiny, math.inf), tiny))
        self.assertFalse(
            numeric_close(math.nextafter(math.nextafter(tiny, math.inf), math.inf), tiny)
        )

    def test_numeric_close_tolerance_rules(self):
        self.assertTrue(numeric_close(1.0 + 1e-10, 1.0, 1e-9))
        self.assertFalse(numeric_close(1.0 + 2e-9, 1.0, 1e-9))
        self.assertTrue(numeric_close(0.0, 0.0))
        self.assertFalse(numeric_close(1e-300, 0.0))
        # values_match is length-sensitive.
        self.assertFalse(values_match((1.0,), (1.0, 2.0)))


class CliAndDemoTests(unittest.TestCase):
    def test_correction_cli_runs_full_scenario_and_writes_report(self):
        with tempfile.TemporaryDirectory(prefix="tf-cli-") as tmp:
            proc = subprocess.run(
                [sys.executable, "-m", "tensorfrontier.correction_cli",
                 "--outdir", tmp],
                cwd=str(WORKSPACE),
                capture_output=True,
                text=True,
                timeout=180,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr[-2000:])
            self.assertIn("CORRECTION WORKFLOW PASS", proc.stdout)
            report = Path(tmp) / "correction_delivery_report.json"
            self.assertTrue(report.exists())
            data = json.loads(report.read_text(encoding="utf-8"))
            self.assertEqual(data["orders"]["WO-001"]["status"], "delivered")
            self.assertEqual(
                data["distributions"]["DIST-SPLIT"]["centralized"]["new_values"],
                [222.0, 433.0],
            )
            archives = list((Path(tmp) / "archives").glob("*.archive.json"))
            self.assertEqual(len(archives), 11)

    def test_existing_compile_demo_flow_still_passes(self):
        from tensorfrontier.demo import main as demo_main

        demo_main("compile")  # prints PASS and asserts internally


if __name__ == "__main__":
    unittest.main(verbosity=2)
