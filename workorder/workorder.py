"""Work-order data model, the recorded acceptance network, exact reference.

The acceptance small network is the project's fixed recorded sample
``tensorfrontier.demo.example`` (exact integer literals).  The work-order
JSON files in ``data/`` add the device allocations, public formats, byte
quotas and per-coordinate absolute-error limits.  This module is the single
place where the spec is validated and turned into executable objects.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from fractions import Fraction as F
from pathlib import Path
from typing import Any

from tensorfrontier.demo import example as recorded_example
from tensorfrontier.network import compile as compile_network
from tensorfrontier.planner import optimize
from tensorfrontier.runtime import bind as bind_network
from tensorfrontier.tensor import Tensor

from .formats import REGISTRY, get_format

HANDOFF_FORMAT_VERSION = "tf-handoff/1"
CERT_RECEIPT_VERSION = "tf-cert-receipt/1"


# ---------------------------------------------------------------------------
# Exact mathematical reference for the recorded acceptance net.
# ---------------------------------------------------------------------------
def exact_integer_reference(operands, output_axes: tuple[str, ...]) -> list[int]:
    """Independent exact oracle: enumerate every output coordinate and the
    full hidden-axis Cartesian product, summing integer products with exact
    Python integer arithmetic.  This is the centralized reference of the order.
    """
    sizes: dict[str, int] = {}
    for t in operands:
        for axis, dim in zip(t.axes, t.shape):
            if axis in sizes and sizes[axis] != dim:
                raise ValueError(f"conflicting size for axis {axis}")
            sizes[axis] = dim
    for axis in output_axes:
        if axis not in sizes:
            raise ValueError(f"unknown output axis {axis}")
    hidden = tuple(a for a in sizes if a not in output_axes)

    def row_major_strides(axes):
        shape = [sizes[a] for a in axes]
        strides = []
        p = 1
        for dim in reversed(shape):
            strides.append(p)
            p *= dim
        return tuple(reversed(strides))

    def index_of(tensor: Tensor, lookup: dict[str, int]) -> int:
        return sum(lookup[a] * s for a, s in zip(tensor.axes, row_major_strides(tensor.axes)))

    from itertools import product

    result: list[int] = []
    for out_coord in product(*(range(sizes[a]) for a in output_axes)):
        lookup = dict(zip(output_axes, out_coord))
        total = 0
        for hidden_coord in product(*(range(sizes[a]) for a in hidden)):
            lookup.update(zip(hidden, hidden_coord))
            term = 1
            for t in operands:
                term *= int(t.values[index_of(t, lookup)])
            total += term
        result.append(total)
    return result


def coordinate_table(network, output_axes: tuple[str, ...]) -> list[dict[str, Any]]:
    from tensorfrontier.coordinates import indices

    rows = []
    for idx, coord in enumerate(indices(network.sizes, output_axes)):
        rows.append({"index": idx, "coord": dict(zip(output_axes, coord))})
    return rows


# ---------------------------------------------------------------------------
# Plan resolution / signatures (the existing logical plan receipt).
# ---------------------------------------------------------------------------
def resolve_plan(network, plan_id: str):
    """Resolve a named allowed plan and re-validate it through the library.

    ``canonical`` is the unique Pareto point of the recorded network
    (minimum work 24 and minimum logical peak 10 slots), i.e. the plan the
    public ``bind(network, budget)`` selects.
    """
    from tensorfrontier.validate import require

    points = optimize(network)
    if plan_id == "canonical":
        plan = points[0]
    else:
        raise ValueError(f"unknown plan_id {plan_id!r}; known: canonical")
    require(network, plan)  # recompute structural + cost receipt invariants
    executable = bind_network(network, 10**9)
    if executable.tree != plan:
        # bind's choose() returns the same frontier object; keep the bound
        # executable whose validation context matches.
        executable = type(executable)(executable.structure, plan, 10**9)
        from tensorfrontier.runtime import validate as validate_exec

        validate_exec(network, executable)
    return plan, executable


def tree_signature(plan) -> dict[str, Any]:
    """Immutable, reviewable S-expression-style receipt of a plan tree."""

    def node(p) -> dict[str, Any]:
        return {
            "mask": p.mask,
            "mask_bits": f"{p.mask:0{max(1, p.mask.bit_length())}b}",
            "axes": list(p.axes),
            "work": p.work,
            "peak": p.peak,
            "held_slots": p.held,
            "left": None if p.left is None else node(p.left),
            "right": None if p.right is None else node(p.right),
        }

    return node(plan)


def tree_sexpr(plan) -> str:
    def node(p) -> str:
        if p.left is None:
            return f"leaf(mask={p.mask:04b},axes={list(p.axes)})"
        return (
            f"node(mask={p.mask:04b},axes={list(p.axes)},"
            f"held={p.held},peak={p.peak},work={p.work},"
            f"L={node(p.left)},R={node(p.right)})"
        )

    return node(plan)


# ---------------------------------------------------------------------------
# Spec loading.
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Arrangement:
    arr_id: str
    device_id: str
    format_id: str
    plan_id: str
    byte_quota: int
    note: str = ""


@dataclass(frozen=True)
class WorkOrder:
    path: Path
    raw: dict[str, Any]
    work_order_id: str
    title: str
    output_axes: tuple[str, ...]
    tolerances: list[float]
    arrangements: tuple[Arrangement, ...]
    devices: dict[str, dict[str, Any]] = field(default_factory=dict)
    quota_default: Optional[int] = None

    @property
    def coordinates(self) -> list[dict[str, Any]]:
        return self.raw["coordinates"]


def _build_recorded_operands(raw_inputs: list[dict[str, Any]]) -> tuple[Tensor, ...]:
    recorded = recorded_example()
    if len(raw_inputs) != len(recorded):
        raise ValueError("work-order input count disagrees with recorded acceptance net")
    operands = []
    for spec, truth in zip(raw_inputs, recorded):
        axes = tuple(spec["axes"])
        shape = tuple(spec["shape"])
        values = tuple(spec["values"])
        if axes != truth.axes or shape != truth.shape or tuple(int(v) for v in values) != tuple(
            int(v) for v in truth.values
        ):
            raise ValueError(
                f"work-order input {spec.get('id')} does not match the precisely recorded "
                "acceptance small network in tensorfrontier.demo.example"
            )
        operands.append(Tensor(axes, shape, values))
    return tuple(operands)


def load_work_order(path: str | Path) -> WorkOrder:
    path = Path(path).resolve()
    raw = json.loads(path.read_text(encoding="utf-8"))
    if raw.get("schema") != "tf-workorder/1":
        raise ValueError("unsupported work-order schema (expected tf-workorder/1)")

    operands = _build_recorded_operands(raw["network"]["inputs"])
    output_axes = tuple(raw["network"]["output_axes"])
    network = compile_network(operands, output_axes)

    # Cross-check the spec's declared exact reference against the independent
    # integer oracle and the library's float reference.
    exact = exact_integer_reference(operands, output_axes)
    declared = [int(v) for v in raw["reference_exact"]]
    if declared != exact:
        raise ValueError(f"declared reference {declared} != exact oracle {exact}")
    from tensorfrontier.reference import evaluate as lib_evaluate

    lib_ref = lib_evaluate(network)
    if [int(round(v)) for v in lib_ref.values] != exact:
        raise ValueError("library reference disagrees with exact integer oracle")

    coords = coordinate_table(network, output_axes)
    tol = raw["abs_tol_by_coordinate"]
    if len(tol) != len(coords):
        raise ValueError("one absolute tolerance per output coordinate required")
    tolerances = [float(v) for v in tol]
    if any(t < 0 for t in tolerances):
        raise ValueError("tolerances must be nonnegative")

    devices = {d["device_id"]: d for d in raw.get("devices", [])}
    arrangements = []
    for a in raw["arrangements"]:
        fmt = get_format(a["format_id"])  # validates known format
        if fmt.bytes_per_element != a.get("format_bytes", fmt.bytes_per_element):
            raise ValueError(f"{a['arrangement_id']}: format byte width mismatch")
        if a["device_id"] not in devices:
            raise ValueError(f"{a['arrangement_id']}: unknown device {a['device_id']}")
        quota = int(a.get("byte_quota", raw.get("resident_byte_quota")))
        if quota < 0:
            raise ValueError("byte quota must be nonnegative")
        # Resolve + validate the plan now so a bad arrangement fails early.
        resolve_plan(network, a["plan_id"])
        arrangements.append(
            Arrangement(
                arr_id=a["arrangement_id"],
                device_id=a["device_id"],
                format_id=a["format_id"],
                plan_id=a["plan_id"],
                byte_quota=quota,
                note=a.get("note", ""),
            )
        )

    return WorkOrder(
        path=path,
        raw=raw,
        work_order_id=raw["work_order_id"],
        title=raw.get("title", ""),
        output_axes=output_axes,
        tolerances=tolerances,
        arrangements=tuple(arrangements),
        devices=devices,
        quota_default=raw.get("resident_byte_quota"),
    )


def build_network(wo: WorkOrder):
    """Rebuild the compiled network from the spec's exact recorded inputs."""
    operands = _build_recorded_operands(wo.raw["network"]["inputs"])
    return compile_network(operands, wo.output_axes), operands
