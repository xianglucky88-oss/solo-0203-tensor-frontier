"""Contract all labels at once as an independent numeric oracle."""

from itertools import product
from math import fsum, prod

from .tensor import Tensor


def evaluate(network, *, max_terms=200000):
    axes = tuple(network.sizes)
    if prod(network.sizes.values()) > max_terms:
        raise ValueError("reference term limit exceeded")
    output = network.output
    hidden = tuple(axis for axis in axes if axis not in output)

    def coords(labels):
        return product(*(range(network.sizes[a]) for a in labels))

    def value(tensor, lookup):
        flat = 0
        for a, size in zip(tensor.axes, tensor.shape):
            flat = flat * size + lookup[a]
        return tensor.values[flat]

    def terms(key):
        for extra in coords(hidden):
            lookup = dict(zip(output + hidden, key + extra))
            yield prod(value(t, lookup) for t in network.inputs)

    return Tensor(
        output,
        tuple(network.sizes[a] for a in output),
        tuple(fsum(terms(k)) for k in coords(output)),
    )
