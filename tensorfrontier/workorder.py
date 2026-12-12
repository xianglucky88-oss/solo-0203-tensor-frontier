"""Work order schema, validation and per-sample stage network construction.

A work order is an immutable JSON document declaring the exact original
inputs, sample identifiers, output axes, permitted device placements and
plans, endpoint storage formats and rounding rules, temporary byte budgets
and per-coordinate tolerances.  Nothing about an execution is inferred: every
numeric rule comes from the order so a plan can be certified before running.
"""

import json
from dataclasses import dataclass
from math import prod

from .network import compile
from .storage import FORMATS
from .tensor import Tensor


@dataclass(frozen=True)
class StageSpec:
    stage_id: str
    operands: tuple
    output_axes: tuple
    handoff_format: str
    rounding: str
    tolerance: float

    @property
    def sizes(self):
        table = {}
        for operand in self.operands:
            for axis, size in zip(operand["axes"], operand["shape"]):
                if table.setdefault(axis, size) != size:
                    raise ValueError(f"inconsistent extent of {axis!r}")
        return table


@dataclass(frozen=True)
class PlacementSpec:
    placement_id: str
    stage_plans: object
    stage_scopes: object
    stage_endpoint_formats: object


@dataclass(frozen=True)
class WorkOrder:
    order_id: str
    sample_ids: tuple
    samples: object
    stages: object
    placements: tuple
    batching: tuple
    input_bytes: int
    raw: object

    def stage(self, stage_id):
        for stage in self.stages:
            if stage.stage_id == stage_id:
                return stage
        raise KeyError(stage_id)

    def placement(self, placement_id):
        for placement in self.placements:
            if placement.placement_id == placement_id:
                return placement
        raise KeyError(placement_id)


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _as_tensor(operand, sample_payloads):
    name = operand["operand"]
    _require(name in sample_payloads, f"missing sample operand {name!r}")
    payload = sample_payloads[name]
    shape = tuple(operand["shape"])
    _require(
        len(payload) == prod(shape),
        f"operand {name!r} payload does not match shape {shape}",
    )
    return Tensor(tuple(operand["axes"]), shape, tuple(payload))


def load_order(path):
    with open(path, "r", encoding="utf-8") as handle:
        raw = json.load(handle)
    return parse_order(raw)


def parse_order(raw):
    _require(isinstance(raw, dict), "work order must be a JSON object")
    order_id = raw["order_id"]
    samples = raw["samples"]
    sample_ids = tuple(samples.keys())
    _require(
        sample_ids and len(set(sample_ids)) == len(sample_ids),
        "sample identifiers must be unique and nonempty",
    )

    operand_names = set()
    handoff_names = set()
    stages = []
    for stage_index, raw_stage in enumerate(raw["stages"]):
        stage_id = raw_stage["stage_id"]
        operands = tuple(raw_stage["operands"])
        _require(1 <= len(operands) <= 8, f"{stage_id}: between 1 and 8 operands")
        for operand in operands:
            _require(
                len(operand["axes"]) == len(set(operand["axes"])),
                f"{stage_id}: operand axes must be unique",
            )
            if stage_index == 0:
                operand_names.add(operand["operand"])
            elif operand is operands[0]:
                # The first operand of a later stage is the prior handoff.
                handoff_names.add(operand["operand"])
            else:
                operand_names.add(operand["operand"])
        output_axes = tuple(raw_stage["output_axes"])
        sizes = StageSpec(
            stage_id, operands, output_axes, None, None, None
        ).sizes
        _require(
            set(output_axes) <= set(sizes),
            f"{stage_id}: output axes must be known labels",
        )
        _require(
            len(output_axes) == len(set(output_axes)),
            f"{stage_id}: output axes must be distinct",
        )
        fmt = raw_stage["handoff_format"]
        _require(fmt in FORMATS, f"{stage_id}: unsupported handoff format {fmt!r}")
        rounding = raw_stage.get("rounding", "half-even")
        _require(rounding == "half-even", f"{stage_id}: unsupported rounding {rounding!r}")
        tolerance = float(raw_stage["tolerance"])
        _require(tolerance > 0, f"{stage_id}: tolerance must be positive")
        stages.append(
            StageSpec(stage_id, operands, output_axes, fmt, rounding, tolerance)
        )
    _require(
        [stage.stage_id for stage in stages] == ["projection", "score"],
        "work order must define exactly the projection and score stages, in order",
    )

    for sample_id, payload in samples.items():
        _require(
            set(payload) == operand_names,
            f"sample {sample_id!r}: payload set must match the original operands "
            f"(handoff tensors are not original inputs)",
        )
        for name, values in payload.items():
            _require(
                isinstance(values, list) and values,
                f"sample {sample_id!r} operand {name!r}: nonempty payload required",
            )
    _require(
        handoff_names and not (handoff_names & operand_names),
        "the score stage must consume a named handoff distinct from raw inputs",
    )

    placements = []
    for raw_placement in raw["placements"]:
        plans = raw_placement["stage_plans"]
        scopes = raw_placement["stage_scopes"]
        formats = raw_placement["stage_endpoint_formats"]
        _require(
            set(plans) == set(scopes) == set(formats) == {s.stage_id for s in stages},
            "placement must name every stage exactly once",
        )
        for stage in stages:
            _require(
                formats[stage.stage_id] in FORMATS,
                "endpoint format must be a supported storage format",
            )
        placements.append(
            PlacementSpec(
                raw_placement["placement_id"],
                dict(plans),
                dict(scopes),
                dict(formats),
            )
        )
    _require(placements, "work order must permit at least one placement")

    batching = tuple(
        tuple(tuple(batch) for batch in partition)
        for partition in raw["batching"]
    )
    fingerprints = {
        tuple(tuple(sorted(batch)) for batch in sorted(partition))
        for partition in batching
    }
    _require(
        len(batching) >= 2 and len(fingerprints) >= 2,
        "work order must offer two distinct legal batching partitions",
    )
    for partition in batching:
        ordered = [sample_id for batch in partition for sample_id in batch]
        _require(
            sorted(ordered) == sorted(sample_ids) and len(ordered) == len(sample_ids),
            "each batching partition must cover every sample exactly once",
        )
        _require(all(partition), "batches must be nonempty")

    input_bytes = 0
    for payload in samples.values():
        for values in payload.values():
            input_bytes += len(values) * 8

    return WorkOrder(
        order_id,
        sample_ids,
        samples,
        tuple(stages),
        tuple(placements),
        batching,
        input_bytes,
        raw,
    )


def stage_network(order, stage, sample_id):
    """Build the labeled tensor network for one sample and one stage."""
    payload = order.samples[sample_id]
    operands = [_as_tensor(operand, payload) for operand in stage.operands]
    return compile(operands, stage.output_axes)


def stage_geometry(order, stage):
    """Compile a sample-independent network for geometry and plan search.

    The first operand of every stage after the first is the handoff tensor;
    its payload is not an original input, so a zero payload of the declared
    shape is synthesized purely to establish the axis geometry.
    """
    operands = []
    first_payload = order.samples[order.sample_ids[0]]
    for index, operand in enumerate(stage.operands):
        name = operand["operand"]
        shape = tuple(operand["shape"])
        if name not in first_payload:
            # Handoff operand: synthesize a zero payload for geometry only.
            payload = [0.0] * prod(shape)
            operands.append(
                Tensor(tuple(operand["axes"]), shape, tuple(payload))
            )
        else:
            payload = first_payload[name]
            operands.append(
                Tensor(tuple(operand["axes"]), shape, tuple(payload))
            )
    return compile(operands, stage.output_axes)
