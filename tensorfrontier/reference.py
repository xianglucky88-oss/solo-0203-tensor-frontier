"""Contract all labels at once as an independent numeric oracle."""

from itertools import product as cartesian
from math import prod

from .offset import position
from .scaled import from_tensor, product, to_float, total
from .tensor import Tensor


def evaluate(network, *, max_terms=200000):
    """Evaluate every output coordinate by exact all-labels-at-once summation."""
    axes = tuple(network.sizes)
    if prod(network.sizes.values()) > max_terms:
        raise ValueError("reference term limit exceeded")
    output = network.output
    hidden = tuple(axis for axis in axes if axis not in output)
    operands = tuple(from_tensor(tensor) for tensor in network.inputs)

    def coords(labels):
        return cartesian(*(range(network.sizes[axis]) for axis in labels))

    def terms(key):
        for extra in coords(hidden):
            lookup = dict(zip(output + hidden, key + extra))
            term = None
            for operand in operands:
                piece = operand.terms[position(operand, lookup)]
                term = piece if term is None else product(term, piece)
            yield term

    return Tensor(
        output,
        tuple(network.sizes[axis] for axis in output),
        tuple(to_float(total(terms(key))) for key in coords(output)),
    )
