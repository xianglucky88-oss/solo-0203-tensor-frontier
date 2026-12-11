"""Search an exact Pareto frontier over binary contraction trees."""

from .boundary import axes_for
from .candidate import Plan
from .cost import contract
from .frontier import nondominated
from .masks import partitions
from .unary import plan as single


def optimize(network):
    if len(network.inputs) == 1:
        return (single(network),)
    axes = axes_for(network)
    frontiers = {}
    for mask in range(1, network.full + 1):
        if mask.bit_count() == 1:
            frontiers[mask] = (Plan(mask, axes[mask], 0, 0, 0),)
            continue
        options = (
            contract(network, a, b, axes[mask])
            for left, right in partitions(mask)
            for p in frontiers[left]
            for q in frontiers[right]
            for a, b in ((p, q), (q, p))
        )
        frontiers[mask] = nondominated(options)
    return frontiers[network.full]
