"""Measure contraction work and peak slots for a specific serial child order."""

from .volume import slots


def joined(network, left, right, result_axes):
    extent = slots(network, set(left.axes) | set(right.axes))
    hold = slots(network, result_axes)
    peak = max(left.peak, left.held + right.peak, left.held + right.held + hold)
    return left.work + right.work + extent, peak, hold
