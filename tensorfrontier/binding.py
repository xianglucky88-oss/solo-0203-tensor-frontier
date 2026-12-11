"""Identify network structure independently of its numerical payload."""


def signature(operands, output):
    return tuple((tensor.axes, tensor.shape) for tensor in operands), tuple(output)
