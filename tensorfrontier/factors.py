"""Register named boolean factors as sets of allowed label combinations."""

from dataclasses import dataclass, field
from math import prod

from .strides import row_major


@dataclass(frozen=True)
class Factor:
    name: str
    axes: tuple
    shape: tuple
    allowed: tuple
    strides: tuple = field(init=False)
    members: frozenset = field(init=False)

    def __post_init__(self):
        name = self.name
        axes = tuple(self.axes)
        shape = tuple(self.shape)
        allowed = tuple(tuple(point) for point in self.allowed)
        if not isinstance(name, str) or not name:
            raise ValueError("factor requires a nonempty name")
        if (
            len(axes) != len(shape)
            or any(not isinstance(axis, str) or not axis for axis in axes)
            or len(set(axes)) != len(axes)
            or any(type(size) is not int or size < 1 for size in shape)
        ):
            raise ValueError("factor axes and extents are invalid")
        seen = set()
        for point in allowed:
            if len(point) != len(axes) or any(
                type(value) is not int or not 0 <= value < size
                for value, size in zip(point, shape)
            ):
                raise ValueError("allowed point outside the factor geometry")
            if point in seen:
                raise ValueError("duplicate allowed combination")
            seen.add(point)
        object.__setattr__(self, "axes", axes)
        object.__setattr__(self, "shape", shape)
        object.__setattr__(self, "allowed", allowed)
        object.__setattr__(self, "strides", row_major(shape))
        object.__setattr__(self, "members", frozenset(allowed))

    @property
    def volume(self):
        return prod(self.shape)

    def admits(self, assignment):
        return tuple(assignment[axis] for axis in self.axes) in self.members
