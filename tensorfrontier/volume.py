"""Calculate scalar slot volume including scalar intermediates."""

from math import prod


def slots(network, axes):
    return prod(network.sizes[name] for name in axes)
