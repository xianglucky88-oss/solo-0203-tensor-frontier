"""Permute an already materialized tensor without changing coordinate values."""

from .coordinates import indices
from .offset import position
from .tensor import Tensor


def permute(tensor, axes):
    axes = tuple(axes)
    if len(axes) != len(tensor.axes) or set(axes) != set(tensor.axes):
        raise ValueError("output order must be a permutation")
    sizes = dict(zip(tensor.axes, tensor.shape))
    result = (
        tensor.values[position(tensor, dict(zip(axes, key)))]
        for key in indices(sizes, axes)
    )
    return Tensor(axes, tuple(sizes[axis] for axis in axes), tuple(result))
