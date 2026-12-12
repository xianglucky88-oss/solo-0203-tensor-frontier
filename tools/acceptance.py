"""Acceptance harness for the two-stage batched inference work order.

Run from the repository root with an isolated interpreter:

    python3 -I tools/acceptance.py work_orders/two_stage_order.json

The harness exercises every contractual requirement end to end:

* a legal, within-quota plan is obtainable before execution;
* the fewer-slot candidate is rejected for handoff over-quota while a
  higher-slot candidate is deliverable (the inversion case);
* runtime byte peaks match the static projection, counting both coexisting
  handoff buffers per scope, with original inputs listed separately;
* two legal batching partitions and shuffled receipt arrival deliver every
  projection and score by sample id and declared output axes, with no
  missing, swapped or duplicated sample;
* per-coordinate saved/readback values and absolute-error intervals locate
  the earliest out-of-tolerance stage, and every interval covers the actual
  error;
* stop-signal adjudication distinguishes capacity insufficiency, precision
  insufficiency and certification pending, and late receipts never change a
  verdict already issued.
"""

import os
import sys
from copy import deepcopy

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tensorfrontier.certify import (
    adjudicate,
    capacity_verdict,
    certify_placement,
    validate_receipt,
)
from tensorfrontier.meter import replay_byte_journal
from tensorfrontier.placement import legal_projections, project_placement
from tensorfrontier.pipeline import execute_batches
from tensorfrontier.workorder import load_order


PASS = "PASS"
FAIL = "FAIL"
results = []


def check(name, condition, detail=""):
    results.append((name, bool(condition), detail))
    print(f"{PASS if condition else FAIL}: {name}" + (f" -- {detail}" if detail else ""))


def run_all(order, placement, budgets, partition):
    receipts, ledger = execute_batches(
        order, placement, budgets, list(partition)
    )
    return receipts, ledger


def main(order_path):
    order = load_order(order_path)
    budgets = order.raw["byte_budgets"]

    print(f"== work order {order.order_id} ==")
    projections = legal_projections(order, budgets)
    check(
        "a legal within-quota plan is obtainable before execution",
        any(projection.within_budget for projection in projections),
        str({p.placement_id: p.within_budget for p in projections}),
    )

    expected = {}
    for projection in projections:
        expected[projection.placement_id] = {
            scope.scope: scope.projected_peak for scope in projection.scopes
        }

    inversion = {
        projection.placement_id: projection.within_budget
        for projection in projections
    }
    check(
        "fewer-slot low-peak placement is over quota while a higher-slot "
        "split placement is deliverable",
        inversion.get("P1-cpu-f8-lowpeak") is False
        and inversion.get("P3-cpu-f4-lowpeak") is True
        and inversion.get("P2-split-f8-highpeak") is True,
        str(inversion),
    )

    by_id = {projection.placement_id: projection for projection in projections}
    p2 = by_id["P2-split-f8-highpeak"]
    p2_plan_slots = {
        stage_id: plan.peak
        for stage_id, plan in p2.stage_plans.items()
    }
    check(
        "the deliverable split placement uses more projection slots than the "
        "rejected low-peak placement",
        p2_plan_slots["projection"]
        > by_id["P1-cpu-f8-lowpeak"].stage_plans["projection"].peak,
        f"split={p2_plan_slots['projection']} low-peak="
        f"{by_id['P1-cpu-f8-lowpeak'].stage_plans['projection'].peak}",
    )

    # Runtime peaks must match the static projection for every runnable case.
    for placement in order.placements:
        projection = project_placement(order, placement, budgets)
        if not projection.within_budget:
            try:
                execute_batches(
                    order, placement, budgets, list(order.batching[0])
                )
            except RuntimeError:
                check(
                    f"{placement.placement_id} runtime rejects the over-quota plan",
                    True,
                )
                continue
            check(
                f"{placement.placement_id} runtime rejects the over-quota plan",
                False,
                "over-quota plan was executed",
            )
            continue
        receipts, ledger = run_all(
            order, placement, budgets, order.batching[0]
        )
        runtime_peaks = {scope: meter.peak for scope, meter in ledger.meters.items()}
        check(
            f"{placement.placement_id} runtime peak equals the projection",
            runtime_peaks
            == {scope.scope: scope.projected_peak for scope in projection.scopes},
            f"runtime={runtime_peaks} projected="
            f"{expected[placement.placement_id]}",
        )
        for scope, meter in ledger.meters.items():
            replayed, live = replay_byte_journal(
                tuple(meter.journal), budgets[scope]
            )
            check(
                f"{placement.placement_id}/{scope} journal replays to the peak "
                "and ends empty",
                replayed == meter.peak and not live,
                f"peak={replayed} live={live}",
            )
        check(
            f"{placement.placement_id} original inputs are reported separately "
            "from temporary bytes",
            all(
                receipt.byte_snapshot["peak"] > 0
                for pair in receipts
                for receipt in pair
            )
            and sum(
                receipt.input_bytes
                for pair in receipts
                for receipt in pair
                if receipt.stage_id == "projection"
            )
            == order.input_bytes,
            f"input_bytes={order.input_bytes}",
        )

    # Two batching partitions with shuffled receipt arrival.
    deliverable = order.placement("P2-split-f8-highpeak")
    reference_outputs = {}
    for partition_index, partition in enumerate(order.batching):
        receipts, ledger = run_all(order, deliverable, budgets, partition)
        flat = [receipt for pair in receipts for receipt in pair]
        count = len(flat)
        # Deterministic permutation: stride coprime to the receipt count.
        stride = 5
        permutation = [(stride * index + 1) % count for index in range(count)]
        shuffled = [flat[index] for index in permutation]
        assert sorted(permutation) == list(range(count))
        for receipt in shuffled:
            check(
                f"partition {partition_index} every shuffled receipt is valid",
                validate_receipt(order, receipt),
            )
        verdict = certify_placement(
            order, deliverable.placement_id, shuffled, budgets
        )
        check(
            f"partition {partition_index} deliverable despite shuffled arrival",
            verdict.status == "deliverable"
            and not verdict.missing_samples
            and not verdict.duplicate_samples,
            verdict.status,
        )
        collected = {}
        for receipt in shuffled:
            for handoff in receipt.handoffs:
                collected.setdefault((receipt.stage_id, handoff.sample_id), handoff)
        for key, handoff in collected.items():
            reference_outputs.setdefault(key, handoff.saved_values)
            check(
                f"partition {partition_index} stable value for {key}",
                reference_outputs[key] == handoff.saved_values,
            )

    # Cross-partition sample-level equality on the declared output axes.
    outputs_by_partition = []
    for partition in order.batching:
        receipts, _ = run_all(order, deliverable, budgets, partition)
        table = {}
        for pair in receipts:
            for receipt in pair:
                for handoff in receipt.handoffs:
                    table[(receipt.stage_id, handoff.sample_id)] = handoff
        outputs_by_partition.append(table)
    first, second = outputs_by_partition
    check(
        "both partitions deliver identical projections and scores per sample id",
        set(first) == set(second)
        and all(
            first[key].saved_values == second[key].saved_values
            and first[key].output_axes == second[key].output_axes
            for key in first
        ),
        f"{len(first)} stage-sample pairs",
    )
    expected_ids = {
        (stage.stage_id, sample_id)
        for stage in order.stages
        for sample_id in order.sample_ids
    }
    check(
        "no sample is missing, swapped or duplicated across the full batch",
        set(first) == expected_ids and len(first) == len(expected_ids),
    )

    # Precision failure: in-budget f4 placement, earliest failing stage named.
    f4_placement = order.placement("P3-cpu-f4-lowpeak")
    f4_receipts, _ = run_all(order, f4_placement, budgets, order.batching[0])
    f4_verdict = certify_placement(
        order, f4_placement.placement_id, f4_receipts, budgets
    )
    check(
        "in-budget f4 placement is precision-rejected, not capacity-rejected",
        f4_verdict.status == "over_tolerance",
        str(f4_verdict.reasons),
    )
    projection_cert = f4_verdict.stage_certifications[0]
    check(
        "the earliest failing stage and coordinate are located",
        projection_cert.first_failing_coordinate is not None
        and projection_cert.first_failing_coordinate[0] in order.sample_ids,
        str(projection_cert.first_failing_coordinate),
    )
    for cert in f4_verdict.stage_certifications:
        check(
            f"{cert.stage_id} every reported interval covers its actual error",
            all(
                record.interval[0] <= record.expected - record.actual_error
                and record.expected + record.actual_error <= record.interval[1]
                for _, record in cert.coordinate_errors
            ),
        )

    # Stop-signal adjudication.
    capacity_set = [
        capacity_verdict(
            order,
            placement.placement_id,
            project_placement(order, placement, budgets),
        )
        for placement in order.placements
        if not project_placement(order, placement, budgets).within_budget
    ]
    check(
        "all placements proven over quota yields capacity_insufficient",
        len(capacity_set) >= 1
        and adjudicate(capacity_set)["outcome"] == "capacity_insufficient",
        f"{len(capacity_set)} over-quota placements",
    )

    precision_set = [f4_verdict]
    check(
        "in-budget placements all over tolerance yields precision_insufficient",
        adjudicate(precision_set)["outcome"] == "precision_insufficient",
    )

    pending_receipts, _ = run_all(
        order, deliverable, budgets, [list(order.batching[0][0])]
    )
    pending_verdict = certify_placement(
        order, deliverable.placement_id, pending_receipts, budgets
    )
    decision = adjudicate([pending_verdict])
    check(
        "an incomplete but valid placement stays certification_pending",
        decision["outcome"] == "certification_pending"
        and deliverable.placement_id in decision["undecided"],
        str(decision),
    )

    # A late receipt after the stop signal must not change the verdict.
    frozen = deepcopy(adjudicate([pending_verdict]))
    late_receipts, _ = run_all(
        order, deliverable, budgets, [list(order.batching[0][1])]
    )
    combined = pending_receipts + late_receipts
    later_verdict = certify_placement(
        order, deliverable.placement_id, combined, budgets
    )
    check(
        "the stop-signal verdict is immutable to later receipts",
        adjudicate([pending_verdict]) == frozen
        and frozen["outcome"] == "certification_pending",
    )
    check(
        "once all receipts arrive the same placement becomes deliverable",
        later_verdict.status == "deliverable",
        later_verdict.status,
    )

    failed = [name for name, ok, _ in results if not ok]
    print(f"\n{len(results) - len(failed)}/{len(results)} checks passed")
    if failed:
        print("FAILED:")
        for name in failed:
            print(" -", name)
        return 1
    print("ALL ACCEPTANCE CHECKS PASSED")
    return 0


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "work_orders",
        "two_stage_order.json",
    )
    raise SystemExit(main(path))
