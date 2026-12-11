"""Unify shapes into a canonical global label-to-dimension table."""


def collect(operands):
    sizes = {}
    for tensor in operands:
        for axis, size in zip(tensor.axes, tensor.shape):
            if sizes.setdefault(axis, size) != size:
                raise ValueError(f"inconsistent extent of {axis!r}")
    return sizes
