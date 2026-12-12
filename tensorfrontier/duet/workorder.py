"""Work orders binding a two-party segmented contraction.

A work order names one contracted axis (``split_axis``) whose extent is cut
into disjoint, jointly exhaustive ranges.  Each endpoint only ever receives
the slice of each split-bearing operand for its own range, plus every operand
that does not mention the split axis (the shared inputs the order permits).

Input versions are content hashes of *exactly what the holder receives*, so a
receipt can later prove it was computed from the slice and shared payloads the
order authorized.
"""

import hashlib
from dataclasses import dataclass, field

from ..dimensions import collect

ENDPOINT_A = "A"
ENDPOINT_B = "B"
ENDPOINTS = (ENDPOINT_A, ENDPOINT_B)


def tensor_version(tensor):
    """Content hash of one tensor payload in its declared axis order."""
    digest = hashlib.sha256()
    digest.update(repr(tensor.axes).encode())
    digest.update(repr(tensor.shape).encode())
    digest.update(repr(tensor.values).encode())
    return digest.hexdigest()


def _validate_partition(split_size, ranges):
    if tuple(sorted(ranges)) != ranges:
        raise ValueError("segment ranges must be given in ascending order")
    cursor = 0
    for lo, hi in ranges:
        if type(lo) is not int or type(hi) is not int:
            raise ValueError("segment bounds must be integers")
        if lo != cursor or hi <= lo or hi > split_size:
            raise ValueError("segments must be a disjoint exact cover of the axis")
        cursor = hi
    if cursor != split_size:
        raise ValueError("segments must be a disjoint exact cover of the axis")


@dataclass(frozen=True)
class WorkOrder:
    order_id: str
    sample_id: str
    output_axes: tuple
    split_axis: str
    split_size: int
    # Per endpoint: (lo, hi) half-open range on the split axis.
    segments: dict
    # Per endpoint: cap on logical elements held beyond original inputs.
    budget_caps: dict
    # Ordered operand geometry: (axes, shape) per operand index.
    operand_geometry: tuple
    # Version hashes the endpoint is expected to see, per endpoint.
    # {"A": {"slice": (hash per split operand, aligned on operand index with
    #                  None for non-split operands),
    #        "shared": (hash per non-split operand, None otherwise)}, ...}
    input_versions: dict
    # Names of operands that mention the split axis, in operand order.
    split_operands: tuple = field(default_factory=tuple)

    def __post_init__(self):
        if set(self.segments) != set(ENDPOINTS):
            raise ValueError("work order needs exactly two endpoint segments")
        _validate_partition(
            self.split_size,
            tuple(self.segments[e] for e in ENDPOINTS),
        )
        if set(self.budget_caps) != set(ENDPOINTS):
            raise ValueError("work order needs a cap for each endpoint")
        if len(set(self.output_axes)) != len(self.output_axes):
            raise ValueError("output axes must be distinct")
        if self.split_axis in self.output_axes:
            raise ValueError("split axis must be contracted away")
        for axes, shape in self.operand_geometry:
            if self.split_axis not in axes and len(shape) != len(axes):
                raise ValueError("operand geometry mismatch")

    @property
    def output_shape(self):
        sizes = {}
        for axes, shape in self.operand_geometry:
            for axis, size in zip(axes, shape):
                if sizes.setdefault(axis, size) != size:
                    raise ValueError("inconsistent shared-axis extent")
        return tuple(sizes[axis] for axis in self.output_axes)

    def segment_of(self, endpoint):
        lo, hi = self.segments[endpoint]
        return lo, hi


def build_order(
    order_id,
    sample_id,
    operands,
    output_axes,
    split_axis,
    cut,
    budget_caps,
):
    """Construct a work order from full local operand tensors and a cut.

    ``operands`` are the complete tensors (used only at planning time to hash
    the slices each endpoint will hold); the endpoints themselves never get
    the full tensors.  ``cut`` is the first index owned by endpoint B.
    """
    sizes = collect(operands)
    if split_axis not in sizes:
        raise ValueError("split axis must appear in at least one operand")
    split_size = sizes[split_axis]
    if not 0 < cut < split_size:
        raise ValueError("cut must split the axis into two nonempty ranges")

    geometry = tuple((t.axes, t.shape) for t in operands)
    split_operands = tuple(
        i for i, t in enumerate(operands) if split_axis in t.axes
    )
    segments = {ENDPOINT_A: (0, cut), ENDPOINT_B: (cut, split_size)}

    input_versions = {}
    for endpoint in ENDPOINTS:
        lo, hi = segments[endpoint]
        slice_hashes, shared_hashes = [], []
        for i, tensor in enumerate(operands):
            if split_axis in tensor.axes:
                part = slice_operand(tensor, split_axis, lo, hi)
                slice_hashes.append(tensor_version(part))
                shared_hashes.append(None)
            else:
                slice_hashes.append(None)
                shared_hashes.append(tensor_version(tensor))
        input_versions[endpoint] = {
            "slice": tuple(slice_hashes),
            "shared": tuple(shared_hashes),
        }

    return WorkOrder(
        order_id=order_id,
        sample_id=sample_id,
        output_axes=tuple(output_axes),
        split_axis=split_axis,
        split_size=split_size,
        segments=segments,
        budget_caps=dict(budget_caps),
        operand_geometry=geometry,
        input_versions=input_versions,
        split_operands=split_operands,
    )


def slice_operand(tensor, axis, lo, hi):
    """Return the [lo, hi) slice of ``tensor`` along ``axis`` as a Tensor."""
    from itertools import product

    from ..offset import position
    from ..tensor import Tensor

    if axis not in tensor.axes:
        raise ValueError("operand does not carry the split axis")
    pos = tensor.axes.index(axis)
    new_shape = tuple(
        hi - lo if i == pos else size for i, size in enumerate(tensor.shape)
    )
    ranges = [
        range(lo, hi) if i == pos else range(size)
        for i, size in enumerate(tensor.shape)
    ]
    values = tuple(
        tensor.values[position(tensor, dict(zip(tensor.axes, coord)))]
        for coord in product(*ranges)
    )
    return Tensor(tensor.axes, new_shape, values)
