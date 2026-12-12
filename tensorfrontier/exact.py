"""Exact dyadic arithmetic for partial sums that may leave the float range.

Every input value in this project is a dense ``float``.  Products and sums of
such values are dyadic rationals, so they can be carried exactly as an integer
numerator over a power-of-two denominator.  Partial results that exceed the
ordinary binary64 range therefore survive intact, and the final reading is
rounded to binary64 exactly once.
"""

from dataclasses import dataclass
from math import inf, prod
from itertools import product

from .strides import row_major


def _reduce(num, den):
    if den == 0:
        raise ZeroDivisionError("zero denominator")
    if den < 0:
        num, den = -num, -den
    if num == 0:
        return 0, 1
    if den & (den - 1):
        raise ValueError("exact values must be dyadic")
    while den > 1 and not num & 1:
        num //= 2
        den //= 2
    return num, den


@dataclass(frozen=True, order=True)
class Exact:
    """An exact rational ``num / den`` with ``den`` a power of two."""

    num: int
    den: int = 1

    def __post_init__(self):
        n, d = _reduce(int(self.num), int(self.den))
        object.__setattr__(self, "num", n)
        object.__setattr__(self, "den", d)

    # -- construction -------------------------------------------------
    @classmethod
    def from_float(cls, value):
        if value != value or value in (inf, -inf):
            raise ValueError("exact values require finite inputs")
        return cls(*float(value).as_integer_ratio())

    @classmethod
    def zero(cls):
        return cls(0, 1)

    @classmethod
    def one(cls):
        return cls(1, 1)

    # -- arithmetic ---------------------------------------------------
    def __add__(self, other):
        other = _coerce(other)
        return Exact(self.num * other.den + other.num * self.den, self.den * other.den)

    __radd__ = __add__

    def __neg__(self):
        return Exact(-self.num, self.den)

    def __sub__(self, other):
        return self + (-_coerce(other))

    def __rsub__(self, other):
        return _coerce(other) + (-self)

    def __mul__(self, other):
        other = _coerce(other)
        return Exact(self.num * other.num, self.den * other.den)

    __rmul__ = __mul__

    # -- conversion ---------------------------------------------------
    def to_float(self):
        """Round once to nearest binary64 (ties to even)."""
        if self.num == 0:
            return 0.0
        try:
            return self.num / self.den
        except OverflowError:
            return inf if self.num > 0 else -inf

    def __float__(self):
        return self.to_float()

    def sign(self):
        return (self.num > 0) - (self.num < 0)

    # -- wire format --------------------------------------------------
    def encode(self):
        """Return ``[numerator, denominator exponent]`` as decimal strings."""
        return [str(self.num), str(self.den.bit_length() - 1)]

    @classmethod
    def decode(cls, pair):
        num, shift = pair
        return cls(int(num), 1 << int(shift))


def _coerce(value):
    if isinstance(value, Exact):
        return value
    if isinstance(value, int):
        return Exact(value, 1)
    if isinstance(value, float):
        return Exact.from_float(value)
    return NotImplemented


@dataclass(frozen=True)
class ExactTensor:
    """A dense labeled tensor whose entries are :class:`Exact` values."""

    axes: tuple
    shape: tuple
    values: tuple

    def __post_init__(self):
        axes = tuple(self.axes)
        shape = tuple(int(s) for s in self.shape)
        values = tuple(self.values)
        if len(axes) != len(shape) or len(set(axes)) != len(axes):
            raise ValueError("exact tensor axes must be unique and match shape")
        if len(values) != prod(shape):
            raise ValueError("exact tensor payload size mismatch")
        object.__setattr__(self, "axes", axes)
        object.__setattr__(self, "shape", shape)
        object.__setattr__(self, "values", values)

    @property
    def strides(self):
        return row_major(self.shape)

    def at(self, coordinate):
        flat = 0
        for axis, stride in zip(self.axes, self.strides):
            flat += coordinate[axis] * stride
        return self.values[flat]

    def encode(self):
        return {
            "axes": list(self.axes),
            "shape": list(self.shape),
            "values": [value.encode() for value in self.values],
        }

    @classmethod
    def decode(cls, payload):
        return cls(
            tuple(payload["axes"]),
            tuple(payload["shape"]),
            tuple(Exact.decode(pair) for pair in payload["values"]),
        )


def of_tensor(tensor):
    """Convert a float ``Tensor`` into an exact tensor without rounding."""
    return ExactTensor(
        tensor.axes,
        tensor.shape,
        tuple(Exact.from_float(value) for value in tensor.values),
    )


def of(cls, tensor):
    return of_tensor(tensor)


ExactTensor.of = classmethod(of)


def contract(sizes, axes, tensors, pinned=None):
    """Contract ``tensors`` over every axis not listed in ``axes``.

    The sum is performed exactly; it is never rounded to binary64.  ``pinned``
    restricts some contracted axes to fixed index values, which is how a
    segment's sub-box of the elimination domain is selected.
    """
    axes = tuple(axes)
    pinned = {axis: tuple(keys) for axis, keys in (pinned or {}).items()}
    tensors = tuple(tensors)
    for axis in axes:
        if axis not in sizes:
            raise ValueError(f"unknown output axis {axis!r}")
    domain = set()
    for tensor in tensors:
        for axis, size in zip(tensor.axes, tensor.shape):
            if sizes[axis] != size:
                raise ValueError(f"inconsistent extent of {axis!r}")
            domain.add(axis)
    if not set(axes) <= domain:
        raise ValueError("output axis is absent from the operands")
    if not set(pinned) <= domain or set(pinned) & set(axes):
        raise ValueError("pinned axes must be contracted axes of the operands")
    hidden = tuple(sorted(domain - set(axes)))
    ranges = [pinned.get(axis, tuple(range(sizes[axis]))) for axis in hidden]
    out_shape = tuple(sizes[axis] for axis in axes)
    values = []
    for key in product(*(range(size) for size in out_shape)):
        lookup = dict(zip(axes, key))
        total = Exact.zero()
        for extra in product(*ranges):
            lookup.update(zip(hidden, extra))
            term = Exact.one()
            for tensor in tensors:
                term = term * tensor.at(lookup)
            total = total + term
        values.append(total)
    return ExactTensor(axes, out_shape, tuple(values))
