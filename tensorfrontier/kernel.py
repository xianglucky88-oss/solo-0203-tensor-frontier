"""Materialize a binary or unary contraction in its requested output order."""

from math import fsum

from .coordinates import indices
from .offset import position
from .tensor import Tensor


def contract(sizes, axes, left, right=None):
    domain = set(left.axes) | (set(right.axes) if right is not None else set())
    reduced = tuple(sorted(domain - set(axes)))
    values = []
    for coord in indices(sizes, axes):
        lookup = dict(zip(axes, coord))

        def terms():
            for hidden in indices(sizes, reduced):
                lookup.update(zip(reduced, hidden))
                a = left.values[position(left, lookup)]
                yield a if right is None else a * right.values[position(right, lookup)]

        values.append(fsum(terms()))
    return Tensor(axes, tuple(sizes[axis] for axis in axes), tuple(values))
