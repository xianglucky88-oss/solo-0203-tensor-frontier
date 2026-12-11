"""Keep internal labels until all incident operands have been consumed."""

from .incidents import incidence


def axes_for(network):
    masks = incidence(network)
    boundaries = {network.full: network.output}
    for mask in range(1, network.full):
        if mask.bit_count() == 1:
            boundaries[mask] = network.inputs[mask.bit_length() - 1].axes
        else:
            boundaries[mask] = tuple(
                axis
                for axis, owners in sorted(masks.items())
                if owners & mask and (owners & ~mask or axis in network.output)
            )
    return boundaries
