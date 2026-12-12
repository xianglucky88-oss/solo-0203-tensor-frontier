"""Canonical, independently checkable correction-delivery scenarios.

This module is the executable specification narrative for the additive
correction workflow:

* WO-001 is the mandatory small single-input work order with registered
  coordinates and explicit archive / worker-resident byte quotas.
* WO-002 exercises two inputs corrected together, under two receipt
  distributions (one combined archive vs two split archives), checked against
  the same complete source batch and the same centralized corrected result.
  It also proves the joint change differs from the sum of the two separate
  changes (the contraction contains the product of the two corrected slots).
* WO-007 proves different stations' corrections to one coordinate sum and a
  resend is counted once.
* WO-003 / WO-004 produce evidence-backed archive-over-limit and
  worker-resident-over-limit reports separately.
* WO-005 / WO-006 cover pending editions and same-version identity conflicts.
* WO-008 / WO-009 preserve a nonzero signed change when six-decimal
  publication rounding makes old and new values identical.

Run with ``python3 -m tensorfrontier.corrections``.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from .corrections import (
    DEFAULT_REL_TOL,
    ARCHIVE_FORMAT,
    BatchReport,
    CorrectionReceipt,
    HandoverArchive,
    MandatorySingleInputLoad,
    NetworkGeometry,
    OrderReport,
    ReceiptLedger,
    WorkOrder,
    ArchiveReceiver,
    CorrectionDelivery,
    encode_archive,
    geometry_from_tensors,
    numeric_close,
    process_batch,
    process_order,
    source_digest,
)
from .network import compile
from .reference import evaluate
from .runtime import bind
from .execute import run
from .tensor import Tensor

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent
DELIVERIES_DIR = WORKSPACE_ROOT / "deliveries"

#: Feasible quotas registered by the mandatory first work order.  The measured
#: delta-only envelope is a few hundred bytes and the isolated worker peak is
#: well below 32 MiB on the reference runtime.
WO1_ARCHIVE_CAP = 4096
WO1_WORKER_RSS_CAP = 32 * 1024 * 1024

GENEROUS_ARCHIVE_CAP = 8192
GENEROUS_WORKER_RSS_CAP = 32 * 1024 * 1024

#: Deliberately tight quotas used only to produce verifiable over-limit evidence.
TIGHT_ARCHIVE_CAP = 128
TIGHT_WORKER_RSS_CAP = 256 * 1024

ROUND_NDIGITS = 6
# A grid-exact tiny change (2^-30 ~ 9.31e-10): far below the 1e-6 publication
# rounding step but exactly representable through the float64 contraction grid,
# so the retained signed change matches its nominal value within 1e-9.
TINY_CHANGE = 2.0 ** -30


@dataclass(frozen=True)
class NetworkFixture:
    name: str
    geometry: NetworkGeometry
    sources: tuple[Tensor, ...]
    handover: HandoverArchive
    old_values: tuple[float, ...]


def mandatory_network() -> NetworkFixture:
    """Small single-input batch: F(s, f) contracted over f to output axis s."""
    f_tensor = Tensor(("s", "f"), (2, 2), (1.0, 2.0, 3.0, 4.0))
    geometry = geometry_from_tensors((f_tensor,), ("s",), ("F",))
    network = compile((f_tensor,), ("s",))
    published = run(network, bind(network, 100))
    handover = HandoverArchive(
        version="v0",
        order_id="BATCH-MANDATORY-001",
        geometry=geometry,
        published_values=published.tensor.values,
        source_digests=(source_digest(f_tensor),),
        plan_peak_slots=published.temporary_peak,
        work=published.work,
        note="previous version batch inference delivery",
    )
    return NetworkFixture(
        name="mandatory-single-input",
        geometry=geometry,
        sources=(f_tensor,),
        handover=handover,
        old_values=tuple(published.tensor.values),
    )


def nonlinear_network() -> NetworkFixture:
    """Two-input network with a shared contracted axis k.

    A(s, k) * B(k), output (s,).  Correcting A[s=0, k=0] and B[k=0] hits the
    same contraction term, so the joint change includes the cross product.
    """
    a_tensor = Tensor(("s", "k"), (2, 2), (1.0, 2.0, 3.0, 4.0))
    b_tensor = Tensor(("k",), (2,), (10.0, 100.0))
    geometry = geometry_from_tensors((a_tensor, b_tensor), ("s",), ("A", "B"))
    network = compile((a_tensor, b_tensor), ("s",))
    published = run(network, bind(network, 100))
    handover = HandoverArchive(
        version="v0",
        order_id="BATCH-NONLINEAR-002",
        geometry=geometry,
        published_values=published.tensor.values,
        source_digests=(source_digest(a_tensor), source_digest(b_tensor)),
        plan_peak_slots=published.temporary_peak,
        work=published.work,
        note="two-input batch with shared axis k",
    )
    return NetworkFixture(
        name="two-input-interaction",
        geometry=geometry,
        sources=(a_tensor, b_tensor),
        handover=handover,
        old_values=tuple(published.tensor.values),
    )


def explicit_nonlinear(
    a: Tensor, b: Tensor, *, d_a00: float = 0.0, d_b0: float = 0.0
) -> tuple[float, float]:
    """Hand-written oracle for the WO-002 coordinate corrections."""
    a00 = a.values[0] + d_a00  # A[s=0, k=0], row-major offset 0
    a01 = a.values[1]          # A[s=0, k=1]
    a10 = a.values[2]          # A[s=1, k=0]
    a11 = a.values[3]          # A[s=1, k=1]
    b0 = b.values[0] + d_b0    # B[k=0]
    b1 = b.values[1]           # B[k=1]
    return (a00 * b0 + a01 * b1, a10 * b0 + a11 * b1)


@dataclass
class DemoOutcome:
    lines: list[str]
    wo1: OrderReport
    wo1_resend: OrderReport
    batch_together: BatchReport
    batch_split: BatchReport
    wo7: OrderReport
    wo3: OrderReport
    wo4: OrderReport
    wo5: OrderReport
    wo6: OrderReport
    wo8: OrderReport
    wo9: OrderReport
    artifacts_dir: Path | None


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, sort_keys=True, indent=2, allow_nan=False, ensure_ascii=False),
        encoding="utf-8",
    )


def run_demo(
    *,
    verbose: bool = True,
    write_artifacts: bool = True,
    outdir: str | Path | None = None,
) -> DemoOutcome:
    lines: list[str] = []

    def log(text: str = "") -> None:
        lines.append(text)
        if verbose:
            print(text)

    def check(condition: bool, label: str, detail: str = "") -> None:
        if not condition:
            raise AssertionError(f"CHECK FAILED: {label} {detail}")
        log(f"  [OK] {label}" + (f" — {detail}" if detail else ""))

    log("=" * 78)
    log("加性更正交付工作流 / additive correction delivery workflow")
    log("=" * 78)

    artifact_dir: Path | None = None
    if write_artifacts:
        artifact_dir = Path(outdir) if outdir is not None else DELIVERIES_DIR
        (artifact_dir / "archives").mkdir(parents=True, exist_ok=True)

    def save_archive(order_id: str, raw: bytes) -> Path:
        assert artifact_dir is not None
        path = artifact_dir / "archives" / f"{order_id}.archive.json"
        path.write_bytes(raw)
        return path

    # ------------------------------------------------------------------ WO-001
    log("\n[WO-001] 首份工单：必交付的可行单输入负载与双字节额度")
    fx1 = mandatory_network()
    log(f"  上一版交接档案 v0 发布值(输出轴 {fx1.geometry.output}) = {fx1.old_values}")
    load1 = MandatorySingleInputLoad(
        input_id="F",
        coordinates=((0, 0),),
        receipt_count=1,
        archive_byte_limit=WO1_ARCHIVE_CAP,
        worker_rss_limit=WO1_WORKER_RSS_CAP,
    )
    wo1 = WorkOrder(
        order_id="WO-001",
        handover=fx1.handover,
        allowed={"F": frozenset({(0, 0)})},
        archive_byte_limit=WO1_ARCHIVE_CAP,
        worker_rss_limit=WO1_WORKER_RSS_CAP,
        target_version="v1",
        publish_ndigits=ROUND_NDIGITS,
        name="mandatory single-input correction",
        mandatory_load=load1,
    )
    r1 = CorrectionReceipt(
        "R-WO1-001", "station-f-01", "WO-001", "F", (0, 0), 0.5, "v1"
    )
    raw1 = encode_archive(wo1, (r1,))
    # The registered mandatory load declares its measured feasible payload size.
    load1 = replace(load1, payload_bytes=len(raw1))
    wo1 = replace(wo1, mandatory_load=load1)
    check(
        wo1.mandatory_load.payload_bytes == len(raw1) <= wo1.archive_byte_limit,
        "WO-001 标明可行单输入负载的实测档案字节且不超额度",
        f"payload={len(raw1)}B cap={wo1.archive_byte_limit}B",
    )
    path1 = save_archive("WO-001", raw1)
    received1 = ArchiveReceiver().receive_path(path1)
    check(
        received1.received_bytes == len(raw1) == path1.stat().st_size,
        "档案字节按接收方实际收到总数计量",
        f"received={received1.received_bytes}B file={path1.stat().st_size}B",
    )
    ledger1 = ReceiptLedger()
    rep1 = process_order(wo1, raw1, sources=fx1.sources, ledger=ledger1)
    d1: CorrectionDelivery = rep1.delivery  # type: ignore[assignment]
    check(rep1.status == "delivered" and rep1.deliverable, "WO-001 有效更正交付", rep1.status)
    check(d1.new_values == (3.5, 7.0), "WO-001 新值按原样本轴排列", f"new={d1.new_values}")
    check(d1.changes == (0.5, 0.0), "WO-001 有符号变化", f"changes={d1.changes}")
    check(d1.numeric_verified, "WO-001 独立工作进程数值核对一致", f"rss={d1.worker_peak_rss_bytes}B")
    check(d1.archive_bytes <= wo1.archive_byte_limit, "WO-001 档案在字节上限内",
          f"{d1.archive_bytes}/{wo1.archive_byte_limit}B")
    check(0 < d1.worker_peak_rss_bytes <= wo1.worker_rss_limit,
          "WO-001 验收进程驻留峰值在额度内",
          f"{d1.worker_peak_rss_bytes}/{wo1.worker_rss_limit}B")
    check(rep1.sources_verified, "WO-001 完整来源与交接档案摘要一致")
    check(not any(k == "values" for k in received1.envelope), "WO-001 档案不含整批原输入")

    log("  重送同一档案（同一回执身份），只计一次：")
    rep1_resend = process_order(wo1, raw1, sources=fx1.sources, ledger=ledger1)
    check(rep1_resend.status == "duplicate_resend", "重送识别为重复且不重复生效",
          rep1_resend.status)
    check(rep1_resend.delivery is None and rep1_resend.counts.get("duplicates") == 1,
          "重送不产生第二份更正结果")

    # ------------------------------------------------------------- WO-002 split
    log("\n[WO-002] 两个输入同时更正：联合变化 vs 各自单独变化之和")
    fx2 = nonlinear_network()
    log(f"  上一版发布值(输出轴 {fx2.geometry.output}) = {fx2.old_values} "
        f"（手算 y_s = A[s,0]*B[0] + A[s,1]*B[1]）")
    r_a = CorrectionReceipt("R-N2-A", "station-a", "WO-002T", "A", (0, 0), 1.0, "v1")
    r_b = CorrectionReceipt("R-N2-B", "station-b", "WO-002T", "B", (0,), 1.0, "v1")
    wo_together = WorkOrder(
        "WO-002T", fx2.handover,
        {"A": frozenset({(0, 0)}), "B": frozenset({(0,)})},
        GENEROUS_ARCHIVE_CAP, GENEROUS_WORKER_RSS_CAP,
        target_version="v1", publish_ndigits=9,
        name="distribution 1: one combined archive",
    )
    raw_together = encode_archive(wo_together, (r_a, r_b))
    save_archive("WO-002T", raw_together)
    batch_t = process_batch(
        "DIST-TOGETHER", [(wo_together, raw_together)], sources=fx2.sources
    )

    r_a_split = replace(r_a, order_id="WO-002A")
    r_b_split = replace(r_b, order_id="WO-002B")
    wo_a = WorkOrder(
        "WO-002A", fx2.handover, {"A": frozenset({(0, 0)})},
        GENEROUS_ARCHIVE_CAP, GENEROUS_WORKER_RSS_CAP,
        target_version="v1", publish_ndigits=9,
        name="distribution 2a: A correction archive",
    )
    wo_b = WorkOrder(
        "WO-002B", fx2.handover, {"B": frozenset({(0,)})},
        GENEROUS_ARCHIVE_CAP, GENEROUS_WORKER_RSS_CAP,
        target_version="v1", publish_ndigits=9,
        name="distribution 2b: B correction archive",
    )
    raw_a = encode_archive(wo_a, (r_a_split,))
    raw_b = encode_archive(wo_b, (r_b_split,))
    save_archive("WO-002A", raw_a)
    save_archive("WO-002B", raw_b)
    batch_s = process_batch(
        "DIST-SPLIT", [(wo_a, raw_a), (wo_b, raw_b)], sources=fx2.sources
    )

    ct = batch_t.centralized
    cs = batch_s.centralized
    assert ct is not None and cs is not None
    hand_joint = explicit_nonlinear(fx2.sources[0], fx2.sources[1], d_a00=1.0, d_b0=1.0)
    check(hand_joint == (222.0, 433.0), "联合结果手算核对", f"hand={hand_joint}")
    check(ct.new_values == hand_joint == (222.0, 433.0),
          "分配一(合一回执)集中新值正确", f"new={ct.new_values}")
    check(cs.new_values == hand_joint == (222.0, 433.0),
          "分配二(拆分回执)集中新值与同一完整来源核对一致", f"new={cs.new_values}")
    check(ct.changes == cs.changes == (12.0, 3.0),
          "两种回执分配的有符号变化一致", f"joint changes={cs.changes}")
    check(ct.numeric_verified and cs.numeric_verified,
          "两种分配均通过独立验收工作进程核对",
          f"rss together={ct.worker_peak_rss_bytes} split={cs.worker_peak_rss_bytes}")

    da = batch_s.report("WO-002A").delivery
    db = batch_s.report("WO-002B").delivery
    assert da is not None and db is not None
    hand_a = explicit_nonlinear(fx2.sources[0], fx2.sources[1], d_a00=1.0)
    hand_b = explicit_nonlinear(fx2.sources[0], fx2.sources[1], d_b0=1.0)
    check(da.new_values == hand_a == (220.0, 430.0) and da.changes == (10.0, 0.0),
          "仅更正 A 的单独变化", f"A-only new={da.new_values} changes={da.changes}")
    check(db.new_values == hand_b == (211.0, 433.0) and db.changes == (1.0, 3.0),
          "仅更正 B 的单独变化", f"B-only new={db.new_values} changes={db.changes}")
    sum_separate = tuple(x + y for x, y in zip(da.changes, db.changes))
    joint = cs.changes
    check(joint != sum_separate,
          "联合变化不等于各自单独变化之和",
          f"joint={joint} sum(A-only+B-only)={sum_separate}")
    cross = joint[0] - sum_separate[0]
    check(abs(cross - 1.0) <= 1e-12,
          "差异正是同一项内的交叉乘积 δA·δB = 1×1 = 1",
          f"cross term={cross!r}")

    # ------------------------------------------------------------- WO-007 sum
    log("\n[WO-007] 不同站对同一坐标的有效加性更正共同生效；重送只计一次")
    wo7 = WorkOrder(
        "WO-007", fx1.handover, {"F": frozenset({(0, 0)})},
        GENEROUS_ARCHIVE_CAP, GENEROUS_WORKER_RSS_CAP,
        target_version="v1", publish_ndigits=9,
        name="two stations one coordinate plus inline resend",
    )
    s1 = CorrectionReceipt("R-SUM-1", "station-x", "WO-007", "F", (0, 0), 0.2, "v1")
    s2 = CorrectionReceipt("R-SUM-2", "station-y", "WO-007", "F", (0, 0), 0.3, "v1")
    s1_resend = replace(s1)
    raw7 = encode_archive(wo7, (s1, s2, s1_resend))
    save_archive("WO-007", raw7)
    rep7 = process_order(wo7, raw7, sources=fx1.sources)
    d7 = rep7.delivery  # type: ignore[assignment]
    check(rep7.status == "delivered", "WO-007 交付", rep7.status)
    check(rep7.counts["applicable"] == 2 and rep7.counts["duplicates"] == 1,
          "两条不同站更正生效，一条同身份重送去重", str(rep7.counts))
    check(len(d7.effective) == 1 and d7.effective[0].delta == 0.5,
          "同一坐标 Δ = 0.2 + 0.3 = 0.5（共同生效）",
          f"effective={d7.effective[0].delta} stations={d7.effective[0].stations}")
    check(set(d7.effective[0].stations) == {"station-x", "station-y"},
          "汇总记录保留两个站")
    check(d7.new_values == (3.5, 7.0) and d7.changes == (0.5, 0.0),
          "汇总后的集中结果与变化", f"new={d7.new_values} changes={d7.changes}")
    check(d7.resend_count == 1, "交付台账记录重送次数为 1")

    # ----------------------------------------------------------- WO-003 archive
    log("\n[WO-003] 档案超上限：以实际接收字节给出可核对依据（与驻留超限分别报告）")
    wo3 = WorkOrder(
        "WO-003", fx1.handover,
        {"F": frozenset({(0, 0), (1, 1)})},
        TIGHT_ARCHIVE_CAP, GENEROUS_WORKER_RSS_CAP,
        target_version="v1",
    )
    raw3 = encode_archive(
        wo3,
        (
            CorrectionReceipt("R-OL-1", "station-z", "WO-003", "F", (0, 0), 0.1, "v1"),
            CorrectionReceipt("R-OL-2", "station-z", "WO-003", "F", (1, 1), 0.2, "v1"),
        ),
    )
    save_archive("WO-003", raw3)
    rep3 = process_order(wo3, raw3, sources=fx1.sources)
    check(rep3.status == "archive_over_limit" and not rep3.deliverable,
          "WO-003 判定档案超限", rep3.status)
    ev3 = rep3.archive_overrun
    assert ev3 is not None
    check(ev3.measured == len(raw3) > ev3.limit == TIGHT_ARCHIVE_CAP,
          "档案超限证据含实测/上限/超额",
          f"measured={ev3.measured} limit={ev3.limit} excess={ev3.excess}")
    check(rep3.delivery is None and rep3.resident_overrun is None,
          "档案超限时不运行验收交付，且不混入驻留超限类别")

    # ------------------------------------------------------------ WO-004 RSS
    log("\n[WO-004] 更正验收工作进程驻留超上限：独立实测峰值并单独报告")
    wo4 = WorkOrder(
        "WO-004", fx1.handover, {"F": frozenset({(0, 1)})},
        GENEROUS_ARCHIVE_CAP, TIGHT_WORKER_RSS_CAP,
        target_version="v1",
    )
    raw4 = encode_archive(
        wo4,
        (CorrectionReceipt("R-RSS-1", "station-rss", "WO-004", "F", (0, 1), 0.25, "v1"),),
    )
    save_archive("WO-004", raw4)
    rep4 = process_order(wo4, raw4, sources=fx1.sources)
    check(rep4.status == "worker_resident_over_limit" and not rep4.deliverable,
          "WO-004 判定更正驻留超限", rep4.status)
    ev4 = rep4.resident_overrun
    assert ev4 is not None
    check(ev4.measured > ev4.limit == TIGHT_WORKER_RSS_CAP and ev4.excess > 0,
          "驻留超限证据来自独立进程峰值水标",
          f"measured={ev4.measured}B limit={ev4.limit}B excess={ev4.excess}B")
    check(rep4.archive_overrun is None, "档案未超限，两类超额分别报告")
    check(rep4.delivery is not None and rep4.delivery.new_values == (3.25, 7.0)
          and rep4.delivery.numeric_verified,
          "超限证据同时保留可核对的正确计算结果",
          f"new={rep4.delivery.new_values} verified={rep4.delivery.numeric_verified}")

    # ------------------------------------------------------------ WO-005 pending
    log("\n[WO-005] 待定版次：单列待确认，绝不报成真实无变化")
    wo5 = WorkOrder(
        "WO-005", fx1.handover,
        {"F": frozenset({(0, 0), (1, 0)})},
        GENEROUS_ARCHIVE_CAP, GENEROUS_WORKER_RSS_CAP,
        target_version="v1",
    )
    raw5 = encode_archive(
        wo5,
        (
            CorrectionReceipt("R-PEND-1", "station-p", "WO-005", "F", (0, 0), 0.1, None),
            CorrectionReceipt("R-PEND-2", "station-p", "WO-005", "F", (1, 0), 0.2, "pending"),
        ),
    )
    save_archive("WO-005", raw5)
    rep5 = process_order(wo5, raw5, sources=fx1.sources)
    check(rep5.status == "pending_version" and not rep5.deliverable,
          "WO-005 状态为待定版次未确认", rep5.status)
    check(len(rep5.pending) == 2 and all(i.code == "pending_version" for i in rep5.pending),
          "两条待定回执单列", f"pending={len(rep5.pending)}")
    check(rep5.delivery is None and rep5.applicable == (),
          "待定回执不产生零变化交付（不能报成真实无变化）")

    # ------------------------------------------------------------ WO-006 conflict
    log("\n[WO-006] 同版冲突：同一回执身份不同载荷，分别报告并排除")
    wo6 = WorkOrder(
        "WO-006", fx1.handover, {"F": frozenset({(0, 0)})},
        GENEROUS_ARCHIVE_CAP, GENEROUS_WORKER_RSS_CAP,
        target_version="v1",
    )
    raw6 = encode_archive(
        wo6,
        (
            CorrectionReceipt("R-CONF-1", "station-c", "WO-006", "F", (0, 0), 0.1, "v1"),
            CorrectionReceipt("R-CONF-1", "station-c", "WO-006", "F", (0, 0), 0.2, "v1"),
        ),
    )
    save_archive("WO-006", raw6)
    rep6 = process_order(wo6, raw6, sources=fx1.sources)
    check(rep6.status == "same_version_conflict" and not rep6.deliverable,
          "WO-006 判定同版冲突", rep6.status)
    check(any(i.code == "same_version_receipt_conflict" for i in rep6.conflicts),
          "冲突记录含可核对的回执身份")
    check(rep6.delivery is None and rep6.applicable == (),
          "冲突副本不参与加性汇总")

    # ------------------------------------------------- WO-008/009 rounding trap
    log(f"\n[WO-008/009] 新旧发布值在 {ROUND_NDIGITS} 位舍入相同，精确变化非零仍保留符号")
    wo8 = WorkOrder(
        "WO-008", fx1.handover, {"F": frozenset({(1, 1)})},
        GENEROUS_ARCHIVE_CAP, GENEROUS_WORKER_RSS_CAP,
        target_version="v1", publish_ndigits=ROUND_NDIGITS,
    )
    raw8 = encode_archive(
        wo8,
        (CorrectionReceipt("R-ROUND-UP", "station-tiny", "WO-008", "F", (1, 1), TINY_CHANGE, "v1"),),
    )
    save_archive("WO-008", raw8)
    rep8 = process_order(wo8, raw8, sources=fx1.sources)
    rec_up = rep8.delivery.change_records[1]  # output coordinate (s=1,)
    check(rep8.status == "delivered" and rep8.delivery.numeric_verified,
          "WO-008 交付且核对一致", rep8.status)
    check(rec_up.rounded_equal and rec_up.change_preserved and rec_up.change != 0.0,
          "正向微小变化在舍入相同下仍保留",
          f"old={rec_up.old_value!r} new={rec_up.new_value!r} change={rec_up.change!r}")
    check(rec_up.change > 0 and numeric_close(rec_up.change, TINY_CHANGE, DEFAULT_REL_TOL),
          "正向变化相对误差 ≤ 1e-9", f"change={rec_up.change!r} expected≈{TINY_CHANGE!r}")

    wo9 = WorkOrder(
        "WO-009", fx1.handover, {"F": frozenset({(1, 1)})},
        GENEROUS_ARCHIVE_CAP, GENEROUS_WORKER_RSS_CAP,
        target_version="v1", publish_ndigits=ROUND_NDIGITS,
    )
    raw9 = encode_archive(
        wo9,
        (CorrectionReceipt("R-ROUND-DOWN", "station-tiny", "WO-009", "F", (1, 1), -TINY_CHANGE, "v1"),),
    )
    save_archive("WO-009", raw9)
    rep9 = process_order(wo9, raw9, sources=fx1.sources)
    rec_dn = rep9.delivery.change_records[1]
    check(rec_dn.rounded_equal and rec_dn.change_preserved and rec_dn.change < 0.0,
          "负向微小变化的符号同样保留", f"change={rec_dn.change!r}")
    check(numeric_close(rec_dn.change, -TINY_CHANGE, DEFAULT_REL_TOL),
          "负向变化相对误差 ≤ 1e-9")

    # Subnormal tolerance rule, exercised at the helper boundary (the end-to-end
    # subnormal worker case is covered by tests/test_corrections.py).
    min_spacing = math.ulp(0.0)
    one_ulp_away = math.nextafter(min_spacing, math.inf)
    two_ulp_away = math.nextafter(one_ulp_away, math.inf)
    check(min_spacing == 5e-324, "最小浮点间距 = 5e-324", f"ulp(0)={min_spacing!r}")
    check(numeric_close(one_ulp_away, min_spacing),
          "次正规变化允许一个最小浮点间距")
    check(not numeric_close(two_ulp_away, min_spacing),
          "超过一个最小间距的次正规偏差不被接受")

    # ------------------------------------------------------------- artifacts
    if artifact_dir is not None:
        _write_json(artifact_dir / "handover-v0-mandatory.json", fx1.handover.to_dict())
        _write_json(artifact_dir / "handover-v0-nonlinear.json", fx2.handover.to_dict())
        summary = {
            "format": "tensorfrontier.correction-delivery-report/1",
            "archive_format": ARCHIVE_FORMAT,
            "work_orders": {
                wo1.order_id: _registration(wo1),
                wo_together.order_id: _registration(wo_together),
                wo_a.order_id: _registration(wo_a),
                wo_b.order_id: _registration(wo_b),
                wo7.order_id: _registration(wo7),
                wo3.order_id: _registration(wo3),
                wo4.order_id: _registration(wo4),
                wo5.order_id: _registration(wo5),
                wo6.order_id: _registration(wo6),
                wo8.order_id: _registration(wo8),
                wo9.order_id: _registration(wo9),
            },
            "orders": {
                "WO-001": rep1.to_dict(),
                "WO-001-resend": rep1_resend.to_dict(),
                "WO-002T": batch_t.reports[0].to_dict(),
                "WO-002A": batch_s.report("WO-002A").to_dict(),
                "WO-002B": batch_s.report("WO-002B").to_dict(),
                "WO-007": rep7.to_dict(),
                "WO-003": rep3.to_dict(),
                "WO-004": rep4.to_dict(),
                "WO-005": rep5.to_dict(),
                "WO-006": rep6.to_dict(),
                "WO-008": rep8.to_dict(),
                "WO-009": rep9.to_dict(),
            },
            "distributions": {
                "DIST-TOGETHER": {
                    "centralized": _central_dict(batch_t),
                },
                "DIST-SPLIT": {
                    "centralized": _central_dict(batch_s),
                },
            },
        }
        _write_json(artifact_dir / "correction_delivery_report.json", summary)
        _write_markdown_report(artifact_dir / "DELIVERY_REPORT.md", locals())
        log(f"\n  交付档案与核对报告已写入: {artifact_dir}")

    log("\n" + "=" * 78)
    log("ALL CORRECTION SCENARIO CHECKS PASSED")
    log("=" * 78)
    return DemoOutcome(
        lines=lines,
        wo1=rep1,
        wo1_resend=rep1_resend,
        batch_together=batch_t,
        batch_split=batch_s,
        wo7=rep7,
        wo3=rep3,
        wo4=rep4,
        wo5=rep5,
        wo6=rep6,
        wo8=rep8,
        wo9=rep9,
        artifacts_dir=artifact_dir,
    )


def _central_dict(batch: BatchReport) -> dict[str, Any] | None:
    import dataclasses

    return dataclasses.asdict(batch.centralized) if batch.centralized else None


def _registration(wo: WorkOrder) -> dict[str, Any]:
    """Serializable work-order registration: allowlist and both byte quotas."""
    return {
        "order_id": wo.order_id,
        "name": wo.name,
        "base_version": wo.handover.version,
        "target_version": wo.target_version,
        "publish_ndigits": wo.publish_ndigits,
        "archive_byte_limit": wo.archive_byte_limit,
        "worker_rss_limit": wo.worker_rss_limit,
        "allowed": {
            input_id: [list(coord) for coord in sorted(coords)]
            for input_id, coords in sorted(wo.allowed.items())
        },
        "mandatory_single_input_load": (
            None
            if wo.mandatory_load is None
            else {
                "input_id": wo.mandatory_load.input_id,
                "coordinates": [list(c) for c in wo.mandatory_load.coordinates],
                "receipt_count": wo.mandatory_load.receipt_count,
                "payload_bytes": wo.mandatory_load.payload_bytes,
                "archive_byte_limit": wo.mandatory_load.archive_byte_limit,
                "worker_rss_limit": wo.mandatory_load.worker_rss_limit,
                "description": wo.mandatory_load.description,
            }
        ),
        "handover_digest": wo.handover.digest(),
    }


def _write_markdown_report(path: Path, ctx: dict[str, Any]) -> None:
    """Write a human-readable evidence table from the scenario locals."""
    rows = [
        ("WO-001", ctx["rep1"].status, ctx["d1"].archive_bytes,
         ctx["d1"].worker_peak_rss_bytes, ctx["d1"].new_values, ctx["d1"].changes),
        ("WO-001-resend", ctx["rep1_resend"].status, None, None, None, None),
        ("WO-002T", ctx["batch_t"].reports[0].status,
         ctx["batch_t"].reports[0].delivery.archive_bytes,
         ctx["batch_t"].centralized.worker_peak_rss_bytes,
         ctx["batch_t"].centralized.new_values, ctx["batch_t"].centralized.changes),
        ("WO-002A", ctx["batch_s"].report("WO-002A").status,
         ctx["batch_s"].report("WO-002A").delivery.archive_bytes,
         ctx["batch_s"].report("WO-002A").delivery.worker_peak_rss_bytes,
         ctx["batch_s"].report("WO-002A").delivery.new_values,
         ctx["batch_s"].report("WO-002A").delivery.changes),
        ("WO-002B", ctx["batch_s"].report("WO-002B").status,
         ctx["batch_s"].report("WO-002B").delivery.archive_bytes,
         ctx["batch_s"].report("WO-002B").delivery.worker_peak_rss_bytes,
         ctx["batch_s"].report("WO-002B").delivery.new_values,
         ctx["batch_s"].report("WO-002B").delivery.changes),
        ("WO-007", ctx["rep7"].status, ctx["d7"].archive_bytes,
         ctx["d7"].worker_peak_rss_bytes, ctx["d7"].new_values, ctx["d7"].changes),
        ("WO-003", ctx["rep3"].status, ctx["rep3"].received_bytes, None, None, None),
        ("WO-004", ctx["rep4"].status, ctx["rep4"].received_bytes,
         ctx["ev4"].measured, ctx["rep4"].delivery.new_values, ctx["rep4"].delivery.changes),
        ("WO-005", ctx["rep5"].status, ctx["rep5"].received_bytes, None, None, None),
        ("WO-006", ctx["rep6"].status, ctx["rep6"].received_bytes, None, None, None),
        ("WO-008", ctx["rep8"].status, ctx["rep8"].delivery.archive_bytes,
         ctx["rep8"].delivery.worker_peak_rss_bytes, ctx["rep8"].delivery.new_values,
         ctx["rep8"].delivery.changes),
        ("WO-009", ctx["rep9"].status, ctx["rep9"].delivery.archive_bytes,
         ctx["rep9"].delivery.worker_peak_rss_bytes, ctx["rep9"].delivery.new_values,
         ctx["rep9"].delivery.changes),
    ]
    out = ["# 加性更正交付核对报告", "",
           "| 工单 | 状态 | 档案实测字节 | 验收进程峰值驻留字节 | 新值(输出轴序) | 有符号变化 |",
           "| --- | --- | ---: | ---: | --- | --- |"]
    for oid, status, abytes, rss, new, ch in rows:
        out.append(
            f"| {oid} | `{status}` | {abytes if abytes is not None else '—'} | "
            f"{rss if rss is not None else '—'} | {new if new is not None else '—'} | "
            f"{ch if ch is not None else '—'} |"
        )
    out += [
        "",
        "## 关键核对",
        "",
        f"- 两种回执分配的集中新值均为 `{ctx['cs'].new_values}`，变化均为 `{ctx['cs'].changes}`。",
        f"- 两输入单独变化之和为 `{ctx['sum_separate']}`，联合变化为 `{ctx['joint']}`，"
        f"交叉项 = `{ctx['cross']}`（δA·δB）。",
        f"- WO-003 档案超限证据：实测 {ctx['ev3'].measured} > 上限 {ctx['ev3'].limit}。",
        f"- WO-004 驻留超限证据：实测 {ctx['ev4'].measured} > 上限 {ctx['ev4'].limit}。",
        f"- WO-008 微小正变化 `{ctx['rec_up'].change!r}` 在 6 位舍入相同下保留；"
        f"WO-009 负变化 `{ctx['rec_dn'].change!r}` 保留符号。",
        "",
    ]
    path.write_text("\n".join(out), encoding="utf-8")
