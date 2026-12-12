"""Endpoint storage formats and rounding rules for stage handoffs.

A handoff endpoint stores values in one of the formats declared by the work
order.  ``pack`` renders a Python float into the stored binary payload and
``unpack`` reads it back, so the pipeline always consumes the value actually
saved.  ``half_ulp`` is the largest absolute distance between an arbitrary
finite float in the representable range and its nearest stored value under
round-half-even (one half of the unit in the last place, including the
subnormal spacing at zero).
"""

import math
import struct

FORMATS = ("f8", "f4")


def format_width(fmt):
    """Physical bytes per stored value."""
    if fmt == "f8":
        return 8
    if fmt == "f4":
        return 2
    raise ValueError(f"unknown storage format {fmt!r}")


def _f4_rounded_bits(value):
    """Round a finite double to a binary16 (half) bit pattern, half-even."""
    packed = struct.pack("<e", value)
    return struct.unpack("<H", packed)[0]


def pack(value, fmt):
    if not math.isfinite(value):
        raise ValueError("only finite values can be stored at an endpoint")
    if fmt == "f8":
        return struct.pack("<d", value)
    if fmt == "f4":
        return struct.pack("<H", _f4_rounded_bits(value))
    raise ValueError(f"unknown storage format {fmt!r}")


def unpack(payload, fmt):
    if fmt == "f8":
        return struct.unpack("<d", payload)[0]
    if fmt == "f4":
        return struct.unpack("<e", payload)[0]
    raise ValueError(f"unknown storage format {fmt!r}")


def render(value, fmt):
    """Round one value through the endpoint format and read it back."""
    return unpack(pack(value, fmt), fmt)


def render_tuple(values, fmt):
    return tuple(render(v, fmt) for v in values)


def half_ulp(value, fmt):
    """Half-ULP rounding radius of ``value`` within ``fmt``."""
    if fmt == "f8":
        base, mantissa_bits, min_exp = 2.0, 52, -1022
    elif fmt == "f4":
        base, mantissa_bits, min_exp = 2.0, 10, -14
    else:
        raise ValueError(f"unknown storage format {fmt!r}")
    if value == 0.0:
        return base ** (min_exp - mantissa_bits)
    magnitude = abs(value)
    exponent = math.floor(math.log2(magnitude))
    if exponent < min_exp:
        exponent = min_exp
    return base ** (exponent - mantissa_bits)
