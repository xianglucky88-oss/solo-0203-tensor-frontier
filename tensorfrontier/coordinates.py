"""Enumerate the Cartesian product for a declared axis order."""

from itertools import product


def indices(sizes, axes):
    return product(*(range(sizes[axis]) for axis in axes))
