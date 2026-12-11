"""Store one immutable dense labeled operand and its physical indexing geometry."""

from dataclasses import dataclass, field
from math import isfinite, prod

from .strides import row_major


@dataclass(frozen=True)
class Tensor:
    axes: tuple
    shape: tuple
    values: tuple
    strides: tuple = field(init=False)

    def __post_init__(self):
        axes, shape, values = (
            tuple(self.axes),
            tuple(self.shape),
            tuple(map(float, self.values)),
        )
        if len(axes) != len(shape) or any(
            not isinstance(axis, str) or not axis for axis in axes
        ):
            raise ValueError("axes must be nonempty labels with matching shape")
        if len(set(axes)) != len(axes) or any(
            type(d) is not int or d < 1 for d in shape
        ):
            raise ValueError("axes must be unique and sizes strictly positive")
        if len(values) != prod(shape) or any(not isfinite(v) for v in values):
            raise ValueError("invalid dense tensor payload")
        object.__setattr__(self, "axes", axes)
        object.__setattr__(self, "shape", shape)
        object.__setattr__(self, "values", values)
        object.__setattr__(self, "strides", row_major(shape))
