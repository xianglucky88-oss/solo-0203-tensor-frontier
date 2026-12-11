"""Index the incident operand subset of every tensor label."""


def incidence(network):
    masks = dict.fromkeys(network.sizes, 0)
    for i, tensor in enumerate(network.inputs):
        for axis in tensor.axes:
            masks[axis] |= 1 << i
    return masks
