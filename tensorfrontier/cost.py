"""Instantiate a binary candidate and its argument-order-dependent metric."""

from .candidate import Plan
from .metric import joined


def contract(network, left, right, axes):
    work, peak, hold = joined(network, left, right, axes)
    return Plan(left.mask | right.mask, axes, work, peak, hold, left, right)
