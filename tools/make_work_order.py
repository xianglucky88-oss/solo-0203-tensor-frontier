"""Generate the deterministic two-stage work order used by the acceptance run.

Run from the repository root:

    python3 -I tools/make_work_order.py

The emitted order is fully explicit: exact decimal inputs, sample ids, output
axes, permitted device placements with named binary-tree plans, endpoint
storage formats and rounding rules, per-scope temporary byte budgets, two
legal batching partitions and per-coordinate tolerances.
"""

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def operand_a(sample_index):
    # (s=8, n=6): deterministic decimals with fractional parts.
    return [
        round(0.1 * sample_index + 0.01 * (i + 1) + 0.0007 * ((i * 7) % 11), 6)
        for i in range(48)
    ]


def operand_b():
    return [round(1 + 0.03 * i + 0.001 * ((i * 5) % 7), 6) for i in range(30)]


def operand_c():
    return [
        [1.0, -1.0, 2.0, 0.5, 0.0, 2.0, -2.0, 1.0,
         1.5, -0.5, 0.25, 3.0, -1.0, 2.0, 0.75][i]
        for i in range(15)
    ]


def operand_w():
    # (m=3, q=2)
    return [1.0, 2.0, -1.0, 1.0, 0.5, 1.5]


def build():
    sample_ids = [f"sample-{i:02d}" for i in range(6)]
    samples = {}
    shared_b = operand_b()
    shared_c = operand_c()
    shared_w = operand_w()
    for index, sample_id in enumerate(sample_ids):
        samples[sample_id] = {
            "A": operand_a(index),
            "B": shared_b,
            "C": shared_c,
            "W": shared_w,
        }

    order = {
        "order_id": "WO-two-stage-batched-inference-001",
        "samples": samples,
        "stages": [
            {
                "stage_id": "projection",
                "operands": [
                    {"operand": "A", "axes": ["s", "n"], "shape": [8, 6]},
                    {"operand": "B", "axes": ["n", "k"], "shape": [6, 5]},
                    {"operand": "C", "axes": ["k", "m"], "shape": [5, 3]},
                ],
                "output_axes": ["s", "m"],
                "handoff_format": "f8",
                "rounding": "half-even",
                "tolerance": 1e-9,
            },
            {
                "stage_id": "score",
                "operands": [
                    {"operand": "Z", "axes": ["s", "m"], "shape": [8, 3]},
                    {"operand": "W", "axes": ["m", "q"], "shape": [3, 2]},
                ],
                "output_axes": ["s", "q"],
                "handoff_format": "f8",
                "rounding": "half-even",
                "tolerance": 1e-9,
            },
        ],
        "placements": [
            {
                "placement_id": "P1-cpu-f8-lowpeak",
                "stage_plans": {
                    "projection": "lowest_peak",
                    "score": "lowest_peak",
                },
                "stage_scopes": {
                    "projection": "cpu",
                    "score": "cpu",
                },
                "stage_endpoint_formats": {
                    "projection": "f8",
                    "score": "f8",
                },
            },
            {
                "placement_id": "P2-split-f8-highpeak",
                "stage_plans": {
                    "projection": "second_peak",
                    "score": "lowest_peak",
                },
                "stage_scopes": {
                    "projection": "npu",
                    "score": "cpu",
                },
                "stage_endpoint_formats": {
                    "projection": "f8",
                    "score": "f8",
                },
            },
            {
                "placement_id": "P3-cpu-f4-lowpeak",
                "stage_plans": {
                    "projection": "lowest_peak",
                    "score": "lowest_peak",
                },
                "stage_scopes": {
                    "projection": "cpu",
                    "score": "cpu",
                },
                "stage_endpoint_formats": {
                    "projection": "f4",
                    "score": "f4",
                },
            },
            {
                "placement_id": "P4-split-f8-highest",
                "stage_plans": {
                    "projection": "highest_peak",
                    "score": "lowest_peak",
                },
                "stage_scopes": {
                    "projection": "npu",
                    "score": "cpu",
                },
                "stage_endpoint_formats": {
                    "projection": "f8",
                    "score": "f8",
                },
            },
        ],
        "byte_budgets": {
            "cpu": 500,
            "npu": 580,
        },
        "batching": [
            [["sample-00", "sample-01", "sample-02"],
             ["sample-03", "sample-04", "sample-05"]],
            [["sample-00", "sample-03"],
             ["sample-01", "sample-04"],
             ["sample-02", "sample-05"]],
        ],
    }
    return order


def main():
    target = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "work_orders",
        "two_stage_order.json",
    )
    os.makedirs(os.path.dirname(target), exist_ok=True)
    with open(target, "w", encoding="utf-8") as handle:
        json.dump(build(), handle, indent=2, sort_keys=False)
        handle.write("\n")
    print(target)


if __name__ == "__main__":
    main()
