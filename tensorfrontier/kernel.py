"""Materialize a binary or unary contraction in its requested output order."""

from .coordinates import indices
from .offset import position
from .scaled import ScaledTensor, from_tensor, product, total


def _lift(source):
    return source if isinstance(source, ScaledTensor) else from_tensor(source)


def contract(sizes, axes, left, right=None):
    """Contract exactly, so intermediates never overflow or underflow."""
    left = _lift(left)
    right = None if right is None else _lift(right)
    domain = set(left.axes) | (set(right.axes) if right is not None else set())
    reduced = tuple(sorted(domain - set(axes)))
    axes = tuple(axes)
    terms = []
    for coord in indices(sizes, axes):
        lookup = dict(zip(axes, coord))

        def hidden():
            for extra in indices(sizes, reduced):
                lookup.update(zip(reduced, extra))
                term = left.terms[position(left, lookup)]
                if right is not None:
                    term = product(term, right.terms[position(right, lookup)])
                yield term

        terms.append(total(hidden()))
    return ScaledTensor(axes, tuple(sizes[axis] for axis in axes), tuple(terms))
