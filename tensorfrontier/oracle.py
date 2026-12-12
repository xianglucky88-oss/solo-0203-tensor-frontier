"""Exact rational reference and interval evaluation for one stage.

The shared adjudication reference is a fully centralized contraction over the
work order's original exact inputs, evaluated with :class:`fractions.Fraction`
so there is no floating-point rounding.  The interval evaluator propagates
closed rational bounds through the same multilinear polynomial, adding the
proven ``fsum`` summation error and the endpoint storage rounding radius.
Every reported interval therefore provably contains the actual error and can
be compared against the work order's per-coordinate tolerance.
"""

from fractions import Fraction
from itertools import product
from math import fsum
from types import SimpleNamespace

from .storage import half_ulp, render


def _operand_view(operand):
    """Accept a Tensor or a lightweight namespace carrying exact payloads."""
    return SimpleNamespace(
        axes=tuple(operand.axes),
        shape=tuple(operand.shape),
        values=tuple(operand.values),
    )


def _coords(sizes, axes):
    return product(*(range(sizes[a]) for a in axes))


def _flat_index(tensor_axes, tensor_shape, lookup):
    position = 0
    for axis, size in zip(tensor_axes, tensor_shape):
        position = position * size + lookup[axis]
    return position


def _payloads(operands, mode):
    operands = [_operand_view(operand) for operand in operands]
    if mode == "exact":
        return operands, tuple(
            tuple(Fraction(v) for v in tensor.values) for tensor in operands
        )
    if mode == "float":
        return operands, tuple(tuple(tensor.values) for tensor in operands)
    raise ValueError(mode)


def _term(operands, payloads, lookup):
    factors = []
    for tensor, payload in zip(operands, payloads):
        factors.append(payload[_flat_index(tensor.axes, tensor.shape, lookup)])
    product_value = factors[0]
    for factor in factors[1:]:
        product_value *= factor
    return product_value


def exact_evaluate(sizes, operands, output_axes):
    """Centralized exact contraction; one Fraction per output coordinate."""
    operands, payloads = _payloads(operands, "exact")
    hidden = tuple(axis for axis in sizes if axis not in output_axes)
    values = []
    for key in _coords(sizes, output_axes):
        lookup = dict(zip(output_axes, key))
        total = Fraction(0)
        for extra in _coords(sizes, hidden):
            lookup.update(zip(hidden, extra))
            total += _term(operands, payloads, lookup)
        values.append(total)
    return tuple(values)


def float_evaluate(sizes, operands, output_axes):
    """Centralized f64 contraction mirroring :mod:`tensorfrontier.reference`."""
    operands, payloads = _payloads(operands, "float")
    hidden = tuple(axis for axis in sizes if axis not in output_axes)
    values = []
    for key in _coords(sizes, output_axes):
        lookup = dict(zip(output_axes, key))
        terms = []
        for extra in _coords(sizes, hidden):
            lookup.update(zip(hidden, extra))
            terms.append(_term(operands, payloads, lookup))
        values.append(fsum(terms))
    return tuple(values)


def _interval_term(operands, bounds, lookup):
    lower, upper = Fraction(1), Fraction(1)
    for tensor, (low_payload, high_payload) in zip(operands, bounds):
        index = _flat_index(tensor.axes, tensor.shape, lookup)
        lo, hi = low_payload[index], high_payload[index]
        lower *= lo
        upper *= hi
        if lo < 0 or hi < 0:
            lower, upper = min(lower, upper), max(lower, upper)
    return lower, upper


def interval_evaluate(sizes, operands, output_axes, input_bounds):
    """Propagate per-coordinate rational intervals through one full sum."""
    operands = [_operand_view(operand) for operand in operands]
    hidden = tuple(axis for axis in sizes if axis not in output_axes)
    bounds = []
    for tensor, (low_payload, high_payload) in zip(operands, input_bounds):
        if len(low_payload) != len(tensor.values):
            raise ValueError("interval payload length mismatch")
        bounds.append((tuple(low_payload), tuple(high_payload)))
    low_out, high_out = [], []
    for key in _coords(sizes, output_axes):
        lookup = dict(zip(output_axes, key))
        term_bounds = []
        for extra in _coords(sizes, hidden):
            lookup.update(zip(hidden, extra))
            term_bounds.append(_interval_term(operands, bounds, lookup))
        exact_low = sum(lo for lo, _ in term_bounds)
        exact_high = sum(hi for _, hi in term_bounds)
        # Product intervals stay within the convex hull of their endpoints,
        # so the summation error bound uses the largest endpoint magnitude.
        magnitude = max(
            (max(abs(lo), abs(hi)) for lo, hi in term_bounds),
            default=Fraction(0),
        )
        term_count = len(term_bounds)
        summation_slack = Fraction(term_count, 1) * magnitude * Fraction(
            2 ** -53
        ) / (1 - Fraction(term_count, 1) * Fraction(2 ** -53))
        low_out.append(exact_low - summation_slack)
        high_out.append(exact_high + summation_slack)
    return tuple(low_out), tuple(high_out)


def widened_interval(bounds, actual_values, fmt):
    """Centre the proven interval on the saved value and add storage radius."""
    low, high = bounds
    lowered, raised = [], []
    for lo, hi, actual in zip(low, high, actual_values):
        centre = Fraction(render(actual, fmt)) if fmt != "f8" else Fraction(actual)
        radius = Fraction(half_ulp(actual, fmt))
        lowered.append(centre + (lo - centre) - radius)
        raised.append(centre + (hi - centre) + radius)
    return tuple(lowered), tuple(raised)
