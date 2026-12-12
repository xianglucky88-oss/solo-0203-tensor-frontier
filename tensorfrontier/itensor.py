"""Dense tensors of exact nonnegative integer counts for boolean factor inference."""

from dataclasses import dataclass, field
from math import prod

from .coordinates import indices
from .offset import position
from .strides import row_major


@dataclass(frozen=True)
class ITensor:
    axes: tuple
    shape: tuple
    counts: tuple
    strides: tuple = field(init=False)

    def __post_init__(self):
        axes, shape, counts = tuple(self.axes), tuple(self.shape), tuple(self.counts)
        if len(axes) != len(shape) or any(
            not isinstance(axis, str) or not axis for axis in axes
        ) or len(set(axes)) != len(axes):
            raise ValueError("integer tensor requires unique named axes")
        if any(type(size) is not int or size < 1 for size in shape):
            raise ValueError("integer tensor extents must be positive integers")
        if len(counts) != prod(shape) or any(
            type(value) is not int or value < 0 for value in counts
        ):
            raise ValueError("counts must be nonnegative exact integers matching shape")
        object.__setattr__(self, "axes", axes)
        object.__setattr__(self, "shape", shape)
        object.__setattr__(self, "counts", counts)
        object.__setattr__(self, "strides", row_major(shape))

    @classmethod
    def from_factor(cls, factor):
        values = [0] * factor.volume
        for point in factor.members:
            coordinate = dict(zip(factor.axes, point))
            values[position(factor, coordinate)] = 1
        return cls(factor.axes, factor.shape, tuple(values))


def contract(sizes, axes, left, right=None):
    domain = set(left.axes) | (set(right.axes) if right is not None else set())
    reduced = tuple(sorted(domain - set(axes)))
    counts = []
    for coord in indices(sizes, axes):
        lookup = dict(zip(axes, coord))
        total = 0
        for hidden in indices(sizes, reduced):
            lookup.update(zip(reduced, hidden))
            value = left.counts[position(left, lookup)]
            if right is not None:
                value *= right.counts[position(right, lookup)]
            total += value
        counts.append(total)
    return ITensor(axes, tuple(sizes[axis] for axis in axes), tuple(counts))
