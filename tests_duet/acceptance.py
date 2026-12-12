"""Acceptance harness for two-party segmented contraction.

Run with the isolated interpreter per project policy:

    python3 -I -m tests_duet.acceptance

Scenarios covered:
  1. regular batched samples, each under two legal partitions and different
     inbox delivery orders, compared against the centralized full
     contraction (tensorfrontier.reference.evaluate);
  2. true zeros listed separately, normal nonzero values within 1e-9 relative
     error, subnormals within one minimum float spacing with the correct
     representable nonzero sign;
  3. positive/negative segmented cancellation;
  4. one endpoint's exact per-segment partial sum leaving the finite range
     while every individual product is representable and the merged result is
     finite again;
  5. missing receipts, incompatible versions, conflicting payloads on the same
     coverage, duplicate submissions, and budget violations must not succeed.
"""

import math
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tensorfrontier import Tensor, compile
from tensorfrontier.reference import evaluate
from tensorfrontier.duet import (
    BudgetViolation,
    ENDPOINTS,
    Inbox,
    MergeFailure,
    build_order,
    deliver,
    merge,
    run_endpoint,
)
from tensorfrontier.duet.delivery import endpoint_inputs
from tensorfrontier.duet.receipt import Receipt
from tensorfrontier.duet.summing import cancellable_fsum


# --------------------------------------------------------------------------
# Sample construction
# --------------------------------------------------------------------------

def regular_samples():
    """Two batched samples with cancellation and exact-zero output elements."""
    # A[a,k] @ B[k,b] with shared scalar c; output axes differ per sample.
    A = Tensor(
        ("a", "k"),
        (2, 4),
        (1, -1, 2, -2, 3, 1, -2, -2),
    )
    B = Tensor(
        ("k", "b"),
        (4, 2),
        (1, 0, 1, 1, 0, 1, 1, -1),
    )
    c = Tensor(("c",), (1,), (-1,))
    sample1 = {
        "sample_id": "regular-1",
        "operands": (A, B, c),
        "output_axes": ("b", "a"),
    }

    A2 = Tensor(
        ("a", "k"),
        (3, 3),
        (2, -3, 1, 4, 4, -8, -5, 2, 3),
    )
    B2 = Tensor(
        ("k", "b"),
        (3, 2),
        (1, -2, 1, 0, 1, 2),
    )
    sample2 = {
        "sample_id": "regular-2",
        "operands": (A2, B2),
        "output_axes": ("a", "b"),
    }
    return [sample1, sample2]


def subnormal_sample():
    u = 1e-315
    v = 5e-316
    w = 3e-316
    A = Tensor(
        ("a", "k"),
        (2, 3),
        (
            -u, w, 0.0,         # row 0: negative and positive subnormal outputs
            0.0, v, -v,         # row 1: exact cancellation
        ),
    )
    B = Tensor(
        ("k", "b"),
        (3, 2),
        (
            1.0, 0.0,
            1.0, 1.0,
            1.0, 1.0,
        ),
    )
    # Shared operand: row scaling, including a negative sign flip.
    s = Tensor(("a",), (2,), (1.0, -2.0))
    return {
        "sample_id": "subnormal",
        "operands": (A, B, s),
        "output_axes": ("b", "a"),
    }


def scalar_sample():
    """Fully summed scalar result delivered through the segmented path."""
    K = Tensor(("k",), (5,), (1.5, -2.0, 3.25, 0.0, 4.75))
    return {"sample_id": "scalar", "operands": (K,), "output_axes": ()}


def overflow_sample():
    """Per-endpoint exact segment sum exceeds float range; merged total finite.

    With cut=2 the positive endpoint holds two 1.0e308 terms whose exact sum is
    2.0e308 > max float, while every individual product is representable and
    the full-axis exact sum (1.5e308) is representable again after cancellation.
    """
    big = 1.0e308
    A = Tensor(
        ("a", "k"),
        (2, 4),
        (
            big, big, -big, 0.5 * big,   # row 0: segment overflows, total finite
            big, 0.0, -big, 0.0,        # row 1: segment fits, cancels to zero
        ),
    )
    B = Tensor(("k",), (4,), (1.0,) * 4)
    return {
        "sample_id": "overflow",
        "operands": (A, B),
        "output_axes": ("a",),
    }


# --------------------------------------------------------------------------
# Verification against the centralized contraction
# --------------------------------------------------------------------------

MIN_NORMAL = 2.2250738585072014e-308


def classify_pairs(reference_values, actual_values):
    zeros, normals, subnormals = [], [], []
    for i, (ref, got) in enumerate(zip(reference_values, actual_values)):
        if ref == 0.0:
            zeros.append((i, ref, got))
        elif math.isfinite(ref) and abs(ref) < MIN_NORMAL:
            subnormals.append((i, ref, got))
        else:
            normals.append((i, ref, got))
    return zeros, normals, subnormals


def check_values(reference_values, actual_values, *, label):
    assert len(reference_values) == len(actual_values), "length mismatch"
    zeros, normals, subnormals = classify_pairs(reference_values, actual_values)

    # True zeros are reported on their own terms.
    for i, ref, got in zeros:
        assert got == 0.0, f"{label}[{i}]: exact zero expected, got {got!r}"
        assert math.copysign(1.0, got) == math.copysign(1.0, ref), (
            f"{label}[{i}]: signed zero mismatch"
        )

    # Normal nonzero values: relative error <= 1e-9.
    for i, ref, got in normals:
        rel = abs(got - ref) / abs(ref)
        assert rel <= 1e-9, f"{label}[{i}]: rel error {rel:.3e} ref={ref!r} got={got!r}"

    # Subnormals: at most one minimum float spacing, and correct nonzero sign.
    spacing = math.nextafter(0.0, 1.0) - 0.0  # smallest positive subnormal
    for i, ref, got in subnormals:
        assert got != 0.0, f"{label}[{i}]: subnormal zeroed, ref={ref!r}"
        assert math.copysign(1.0, got) == math.copysign(1.0, ref), (
            f"{label}[{i}]: subnormal sign wrong, ref={ref!r} got={got!r}"
        )
        assert abs(got - ref) <= spacing, (
            f"{label}[{i}]: subnormal off by >1 ULP-of-zero, "
            f"ref={ref!r} got={got!r}"
        )
    return {
        "zeros": len(zeros),
        "normal_nonzero": len(normals),
        "subnormal_nonzero": len(subnormals),
    }


def reference_contraction(sample):
    network = compile(sample["operands"], sample["output_axes"])
    # The shipped single-end oracle uses plain fsum; for the overflow sample
    # the exact total is finite but an intermediate running sum overflows, so
    # build an independent centralized enumeration with cancellation-safe
    # summation.  On ordinary samples this agrees exactly with evaluate().
    from itertools import product

    from tensorfrontier.offset import position

    sizes = network.sizes
    output_axes = sample["output_axes"]
    hidden_axes = tuple(axis for axis in sizes if axis not in output_axes)
    out_values = []
    for out_coord in product(*(range(sizes[a]) for a in output_axes)):
        lookup = dict(zip(output_axes, out_coord))
        terms = []
        for hidden_coord in product(*(range(sizes[a]) for a in hidden_axes)):
            local = dict(zip(hidden_axes, hidden_coord))
            local.update(lookup)
            terms.append(
                math.prod(
                    t.values[position(t, local)] for t in sample["operands"]
                )
            )
        out_values.append(cancellable_fsum(terms))
    ref = Tensor(
        output_axes,
        tuple(sizes[a] for a in output_axes),
        tuple(out_values),
    )
    # Cross-check against the library oracle whenever it can finish.
    try:
        shipped = evaluate(network)
        assert shipped.axes == ref.axes
        for a, b in zip(shipped.values, ref.values):
            assert a == b or (math.isnan(a) and math.isnan(b))
    except OverflowError:
        pass
    return ref


def collect_split_size(sample):
    network = compile(sample["operands"], sample["output_axes"])
    return network.sizes["k"]


# --------------------------------------------------------------------------
# Happy-path delivery
# --------------------------------------------------------------------------

def run_happy_path(sample, cuts, tmpdir):
    operands = sample["operands"]
    network = compile(operands, sample["output_axes"])
    ref = reference_contraction(sample)
    split_axis = "k"
    split_size = network.sizes[split_axis]
    assert all(0 < cut < split_size for cut in cuts), "cuts must be legal partitions"
    stats = []

    for partition_id, cut in enumerate(cuts):
        order = build_order(
            order_id=f"{sample['sample_id']}-p{partition_id}",
            sample_id=sample["sample_id"],
            operands=operands,
            output_axes=sample["output_axes"],
            split_axis=split_axis,
            cut=cut,
            budget_caps={ENDPOINTS[0]: 4096, ENDPOINTS[1]: 4096},
        )
        runs = deliver(order, operands)

        # Peaks are independently observable on the receipts.
        for endpoint in ENDPOINTS:
            run = runs[endpoint]
            assert run.peak_elements <= order.budget_caps[endpoint]
            assert all(r.peak_elements == run.peak_elements for r in run.receipts)

        inbox = Inbox(os.path.join(tmpdir, f"{sample['sample_id']}-p{partition_id}.jsonl"))
        all_receipts = []
        for endpoint in ENDPOINTS:
            all_receipts.extend(runs[endpoint].receipts)
        # Two legal partitions also use different delivery orders.
        inbox.post_many(all_receipts)
        drained = inbox.drain(shuffle=True, seed=1000 + partition_id)

        report = merge(order, drained)
        assert report.success
        counts = check_values(ref.values, report.values, label=sample["sample_id"])
        stats.append((partition_id, cut, report, counts, runs))

        # Axis order actually delivered as requested (coordinate order check).
        assert report.output_axes == sample["output_axes"]
    return stats


# --------------------------------------------------------------------------
# Failure scenarios
# --------------------------------------------------------------------------

def expect_failure(code, fn):
    try:
        fn()
    except MergeFailure as exc:
        assert exc.code == code, f"wanted {code}, got {exc.code}"
        return exc
    except BudgetViolation:
        assert code == "BUDGET_VIOLATION_AT_SOURCE"
        return None
    raise AssertionError(f"expected failure {code} but merge succeeded")


def test_failures(sample, tmpdir):
    operands = sample["operands"]
    order = build_order(
        order_id="fail-base",
        sample_id=sample["sample_id"],
        operands=operands,
        output_axes=sample["output_axes"],
        split_axis="k",
        cut=2,
        budget_caps={ENDPOINTS[0]: 4096, ENDPOINTS[1]: 4096},
    )
    runs = deliver(order, operands)
    good = [r for endpoint in ENDPOINTS for r in runs[endpoint].receipts]

    # 1. Missing receipt: no empty slot may be treated as zero.
    expect_failure("INCOMPLETE_COVERAGE", lambda: merge(order, good[:-1]))

    # 1b. Overlapping (non-identical) coverage cannot be silently merged.
    #     Pick two in-bounds sub-ranges of endpoint B's own segment.
    b_receipt = next(r for r in good if r.endpoint == ENDPOINTS[1])
    b_lo, b_hi = order.segments[ENDPOINTS[1]]
    assert b_hi - b_lo >= 2
    overlap = Receipt(
        b_receipt.order_id,
        b_receipt.sample_id,
        b_receipt.endpoint,
        (b_lo, b_lo + 1),
        b_receipt.split_axis,
        b_receipt.output_axes,
        b_receipt.output_shape,
        b_receipt.slice_versions,
        b_receipt.shared_versions,
        b_receipt.values,
        b_receipt.peak_elements,
        b_receipt.cap,
        31,
    ).with_seal()
    expect_failure(
        "INCOMPLETE_COVERAGE", lambda: merge(order, good + [overlap])
    )

    # 2. Duplicate submission counts once and still succeeds.
    dup_report = merge(order, good + [good[0], good[0]])
    assert dup_report.success
    assert len(dup_report.duplicate_receipts) == 2
    ref = reference_contraction(sample)
    check_values(ref.values, dup_report.values, label="duplicate")

    # 3. Same coverage, different payload: reported, never averaged.
    tampered = Receipt.from_json(good[1].to_json())
    tampered = Receipt(
        tampered.order_id,
        tampered.sample_id,
        tampered.endpoint,
        tampered.coverage,
        tampered.split_axis,
        tampered.output_axes,
        tampered.output_shape,
        tampered.slice_versions,
        tampered.shared_versions,
        tuple(v + 1.0 for v in tampered.values),
        tampered.peak_elements,
        tampered.cap,
        tampered.receipt_index,
    ).with_seal()
    expect_failure("CONFLICTING_PARTIALS", lambda: merge(order, good + [tampered]))

    # 4. Incompatible input version: forged version hashes on an otherwise
    #    valid, uniquely covered receipt (reported separately from payload
    #    conflicts).
    forged = Receipt(
        good[0].order_id,
        good[0].sample_id,
        good[0].endpoint,
        good[0].coverage,
        good[0].split_axis,
        good[0].output_axes,
        good[0].output_shape,
        tuple("0" * 64 if h is not None else None for h in good[0].slice_versions),
        good[0].shared_versions,
        good[0].values,
        good[0].peak_elements,
        good[0].cap,
        99,
    ).with_seal()
    expect_failure(
        "INCOMPATIBLE_INPUT_VERSIONS",
        lambda: merge(order, [forged] + good[1:]),
    )

    # 5. Budget violation at the source endpoint is refused, never marked ok.
    tight = build_order(
        order_id="fail-tight",
        sample_id=sample["sample_id"],
        operands=operands,
        output_axes=sample["output_axes"],
        split_axis="k",
        cut=2,
        budget_caps={ENDPOINTS[0]: 1, ENDPOINTS[1]: 4096},
    )
    raised = False
    try:
        run_endpoint(
            tight,
            ENDPOINTS[0],
            endpoint_inputs(tight, operands, ENDPOINTS[0]),
        )
    except BudgetViolation:
        raised = True
    assert raised, "endpoint over cap must raise"

    # 6. A receipt claiming a peak above the cap is rejected by the merger.
    lying = Receipt(
        good[0].order_id,
        good[0].sample_id,
        good[0].endpoint,
        good[0].coverage,
        good[0].split_axis,
        good[0].output_axes,
        good[0].output_shape,
        good[0].slice_versions,
        good[0].shared_versions,
        good[0].values,
        good[0].cap + 5,
        good[0].cap,
        77,
    ).with_seal()
    expect_failure(
        "BUDGET_VIOLATION",
        lambda: merge(order, [lying] + good[1:]),
    )


def test_overflow_adaptive_split(sample, tmpdir):
    operands = sample["operands"]
    # Naive whole-segment accumulation demonstrates the out-of-range symptom.
    big = 1.0e308
    naive = 0.0
    for _ in range(2):
        naive += big
    assert math.isinf(naive), "test premise: naive segment sum must overflow"
    # Every individual product is representable.
    assert all(math.isfinite(v) for t in operands for v in t.values)

    saw_adaptive_split = False
    for cut in (1, 2, 3):
        order = build_order(
            order_id=f"overflow-{cut}",
            sample_id=sample["sample_id"],
            operands=operands,
            output_axes=sample["output_axes"],
            split_axis="k",
            cut=cut,
            budget_caps={ENDPOINTS[0]: 4096, ENDPOINTS[1]: 4096},
        )
        runs = deliver(order, operands)
        receipts = [r for ep in ENDPOINTS for r in runs[ep].receipts]
        # Adaptive splitting produces finer-than-segment finite receipts on
        # an endpoint whose whole segment would have overflowed (visible on
        # the cut=2 partition where two positives share one endpoint).
        saw_adaptive_split = saw_adaptive_split or any(
            (r.coverage[1] - r.coverage[0])
            < (order.segments[r.endpoint][1] - order.segments[r.endpoint][0])
            for r in receipts
        )
        assert all(math.isfinite(v) for r in receipts for v in r.values)

        inbox = Inbox(os.path.join(tmpdir, f"overflow-{cut}.jsonl"))
        inbox.post_many(receipts)
        report = merge(order, inbox.drain(shuffle=True, seed=cut))
        ref = reference_contraction(sample)
        counts = check_values(ref.values, report.values, label=f"overflow-{cut}")
        assert all(math.isfinite(v) for v in report.values)
        assert counts["zeros"] >= 1

    assert saw_adaptive_split, "expected adaptive sub-block receipts on some partition"


def test_extra_guards(tmpdir):
    sample = regular_samples()[0]
    operands = sample["operands"]
    network = compile(operands, sample["output_axes"])
    order = build_order(
        order_id="guard",
        sample_id=sample["sample_id"],
        operands=operands,
        output_axes=sample["output_axes"],
        split_axis="k",
        cut=2,
        budget_caps={ENDPOINTS[0]: 4096, ENDPOINTS[1]: 4096},
    )

    # 1. Input isolation: an endpoint's split operands are physically shorter
    #    along the split axis; it cannot reconstruct the full operand.
    for endpoint in ENDPOINTS:
        handed = endpoint_inputs(order, operands, endpoint)
        lo, hi = order.segments[endpoint]
        for i, tensor in enumerate(handed):
            if i in order.split_operands:
                axis_pos = tensor.axes.index("k")
                assert tensor.shape[axis_pos] == hi - lo
                assert tensor.shape[axis_pos] < network.sizes["k"]
        assert len(handed) == len(operands)

    # 2. A tampered JSON envelope fails the seal check rather than merging.
    runs = deliver(order, operands)
    good = [r for ep in ENDPOINTS for r in runs[ep].receipts]
    import json as _json

    blob2 = _json.loads(good[0].to_json())
    blob2["coverage"] = [0, 1]
    try:
        Receipt.from_json(_json.dumps(blob2, sort_keys=True))
    except ValueError:
        pass
    else:
        raise AssertionError("coverage tampering was accepted")

    # 3. Tight caps still allow at least one complete in-budget delivery, and
    #    the peaks are independently reported on every receipt.
    measured = {ep: deliver(order, operands)[ep].peak_elements for ep in ENDPOINTS}
    tight_order = build_order(
        order_id="guard-tight",
        sample_id=sample["sample_id"],
        operands=operands,
        output_axes=sample["output_axes"],
        split_axis="k",
        cut=2,
        budget_caps={ep: measured[ep] for ep in ENDPOINTS},
    )
    tight_runs = deliver(tight_order, operands)
    tight_receipts = [
        r for ep in ENDPOINTS for r in tight_runs[ep].receipts
    ]
    report = merge(tight_order, tight_receipts)
    assert report.success
    assert report.per_endpoint_peak == measured
    assert all(r.peak_elements <= r.cap for r in tight_receipts)

    # 4. The merge entry point accepts only order + receipts; no Tensor type
    #    appears anywhere on its call surface.
    import inspect

    params = inspect.signature(merge).parameters
    assert set(params) == {"order", "receipts"}

    # 5. Subnormal tolerance boundaries: one min spacing is accepted in either
    #    direction; a wrong nonzero sign and a >1-spacing error are rejected.
    spacing = math.nextafter(0.0, 1.0) - 0.0
    ref_sub = -(10 * spacing)
    check_values(
        (ref_sub,), (ref_sub + spacing,), label="subnormal-tol-plus"
    )
    check_values(
        (ref_sub,), (ref_sub - spacing,), label="subnormal-tol-minus"
    )
    for bad, why in (
        (abs(ref_sub), "subnormal sign flip"),
        (ref_sub - 2 * spacing, "subnormal beyond one spacing"),
    ):
        try:
            check_values((ref_sub,), (bad,), label=why)
        except AssertionError:
            continue
        raise AssertionError(f"{why} was accepted")

    # 6. Unknown order id on a receipt is refused.
    foreign = Receipt(
        "other-order",
        good[0].sample_id,
        good[0].endpoint,
        good[0].coverage,
        good[0].split_axis,
        good[0].output_axes,
        good[0].output_shape,
        good[0].slice_versions,
        good[0].shared_versions,
        good[0].values,
        good[0].peak_elements,
        good[0].cap,
        55,
    ).with_seal()
    expect_failure("BINDING_ERROR", lambda: merge(order, [foreign] + good[1:]))


def test_scalar_segmented(tmpdir):
    sample = scalar_sample()
    operands = sample["operands"]
    network = compile(operands, ())
    expected = evaluate(network).values
    split_size = network.sizes["k"]
    for cut in (1, split_size - 1):
        order = build_order(
            order_id=f"scalar-{cut}",
            sample_id=sample["sample_id"],
            operands=operands,
            output_axes=(),
            split_axis="k",
            cut=cut,
            budget_caps={ENDPOINTS[0]: 64, ENDPOINTS[1]: 64},
        )
        assert order.output_shape == ()
        runs = deliver(order, operands)
        inbox = Inbox(os.path.join(tmpdir, f"scalar-{cut}.jsonl"))
        receipts = [r for ep in ENDPOINTS for r in runs[ep].receipts]
        inbox.post_many(receipts)
        report = merge(order, inbox.drain(shuffle=True, seed=cut))
        assert report.success
        assert report.values == expected
        assert all(r.peak_elements <= r.cap for r in receipts)
    print(f"  scalar segmented OK: {expected}")


def main():
    with tempfile.TemporaryDirectory() as tmpdir:
        all_stats = []
        regular = regular_samples()
        for index, sample in enumerate(regular):
            split_size = collect_split_size(sample)
            cuts = (1, split_size - 1)
            stats = run_happy_path(sample, cuts=cuts, tmpdir=tmpdir)
            all_stats.extend(stats)
        # The failure matrix needs endpoint B to own at least two split
        # indices, which holds for regular-1 (k=4, cut=2).
        test_failures(regular[0], tmpdir)

        sub_stats = run_happy_path(
            subnormal_sample(),
            cuts=(1, collect_split_size(subnormal_sample()) - 1),
            tmpdir=tmpdir,
        )
        all_stats.extend(sub_stats)
        test_overflow_adaptive_split(overflow_sample(), tmpdir)
        test_scalar_segmented(tmpdir)
        test_extra_guards(tmpdir)

    print("ALL ACCEPTANCE CHECKS PASSED")
    for partition_id, cut, report, counts, runs in all_stats:
        peaks = {ep: runs[ep].peak_elements for ep in ENDPOINTS}
        print(
            f"  order={report.order_id} cut={cut} "
            f"receipts={len(report.accepted_receipts)} "
            f"zeros={counts['zeros']} normal={counts['normal_nonzero']} "
            f"subnormal={counts['subnormal_nonzero']} peaks={peaks}"
        )


if __name__ == "__main__":
    main()
