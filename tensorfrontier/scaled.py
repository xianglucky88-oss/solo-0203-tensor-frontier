"""Carry exact values as integer mantissas scaled by powers of two."""

from dataclasses import dataclass, field
from fractions import Fraction
from math import prod

from .strides import row_major
from .tensor import Tensor


@dataclass(frozen=True)
class Scaled:
    """One exact value ``mantissa * 2**exponent``; zero has both fields zero."""

    mantissa: int
    exponent: int

    def __post_init__(self):
        if type(self.mantissa) is not int or type(self.exponent) is not int:
            raise TypeError("scaled values need an integer mantissa and exponent")


ZERO = Scaled(0, 0)


def normalize(mantissa, exponent):
    """Canonicalize so the mantissa is odd or exactly zero."""
    if mantissa == 0:
        return ZERO
    shift = (mantissa & -mantissa).bit_length() - 1
    if shift:
        mantissa >>= shift
        exponent += shift
    return Scaled(mantissa, exponent)


def from_float(value):
    """Decompose a finite float into its exact scaled form."""
    numerator, denominator = value.as_integer_ratio()
    return normalize(numerator, 1 - denominator.bit_length())


def product(left, right):
    """Exact product of two scaled values."""
    return normalize(left.mantissa * right.mantissa, left.exponent + right.exponent)


def total(terms):
    """Exact sum of scaled values, however wide their exponents spread."""
    terms = [term for term in terms if term.mantissa]
    if not terms:
        return ZERO
    base = min(term.exponent for term in terms)
    mantissa = 0
    for term in terms:
        mantissa += term.mantissa << (term.exponent - base)
    return normalize(mantissa, base)


def to_float(term):
    """Round to the nearest float, ties to even, including subnormals."""
    if not term.mantissa:
        return 0.0
    exact = Fraction(term.mantissa) * Fraction(2) ** term.exponent
    try:
        return float(exact)
    except OverflowError:
        raise OverflowError("exact result is outside the float range") from None


@dataclass(frozen=True)
class ScaledTensor:
    """Dense labeled tensor whose elements are exact scaled values."""

    axes: tuple
    shape: tuple
    terms: tuple
    strides: tuple = field(init=False)

    def __post_init__(self):
        axes, shape, terms = (
            tuple(self.axes),
            tuple(self.shape),
            tuple(self.terms),
        )
        if (
            len(axes) != len(shape)
            or len(set(axes)) != len(axes)
            or any(not isinstance(axis, str) or not axis for axis in axes)
        ):
            raise ValueError("axes must be unique nonempty labels matching the shape")
        if any(type(size) is not int or size < 1 for size in shape):
            raise ValueError("sizes must be strictly positive integers")
        if len(terms) != prod(shape) or any(
            not isinstance(term, Scaled) for term in terms
        ):
            raise ValueError("invalid scaled tensor payload")
        object.__setattr__(self, "axes", axes)
        object.__setattr__(self, "shape", shape)
        object.__setattr__(self, "terms", terms)
        object.__setattr__(self, "strides", row_major(shape))


def from_tensor(tensor):
    """Lift a float tensor into the exact scaled domain."""
    return ScaledTensor(
        tensor.axes, tensor.shape, tuple(from_float(value) for value in tensor.values)
    )


def to_tensor(scaled):
    """Round an exact scaled tensor back to nearest floats."""
    return Tensor(
        scaled.axes, scaled.shape, tuple(to_float(term) for term in scaled.terms)
    )
