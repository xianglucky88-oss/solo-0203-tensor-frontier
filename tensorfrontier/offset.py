"""Translate a global coordinate map to an operand's row-major position."""


def position(tensor, coordinate):
    return sum(
        coordinate[axis] * stride for axis, stride in zip(tensor.axes, tensor.strides)
    )
