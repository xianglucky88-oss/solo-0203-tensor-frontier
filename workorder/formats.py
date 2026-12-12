"""Device storage formats and their *public* rounding rules.

The work order names the storage format used for every device handoff.  This
module emulates the declared rounding rules exactly (Python ``Fraction``
arithmetic, no floating-point rounding in the certificate path) and can
cross-check the IEEE rules against :mod:`struct`.

A format is described by:

* ``bytes_per_element`` -- its actual resident width (the byte-accounting
  quantity the logical slot receipt cannot see);
* a rounding rule :meth:`Format.round_exact` mapping an exact rational value
  to the nearest representable stored value plus its bit pattern and the
  local grid step (used for the rigorous error envelope).

Only formats needed by the issued work orders are registered, but adding a
new public rule is a matter of adding a :class:`Format` entry.
"""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass
from fractions import Fraction as F
from typing import Optional


@dataclass(frozen=True)
class RoundResult:
    bits: int
    value: F
    grid_step: F
    rule: str


@dataclass(frozen=True)
class Format:
    format_id: str
    family: str
    bytes_per_element: int
    rule_description: str
    ebits: Optional[int] = None
    mbits: Optional[int] = None
    grid_step: Optional[F] = None
    tie_mode: str = "rne"  # "rne" (ties to even) or "away" (half away from zero)

    # ------------------------------------------------------------------
    def round_exact(self, x: F) -> RoundResult:
        """Round exact rational ``x`` to the format's stored value."""
        if self.family == "ieee":
            bits, value, step = _round_ieee(x, self.ebits, self.mbits)  # type: ignore[arg-type]
            return RoundResult(bits, value, step, self.rule_description)
        if self.family == "grid_s8":
            return _round_grid_s8(x, self.grid_step, self.tie_mode, self.format_id)  # type: ignore[arg-type]
        raise ValueError(f"unknown format family {self.family!r}")

    def decode(self, bits: int) -> F:
        if self.family == "ieee":
            return _decode_ieee(bits, self.ebits, self.mbits)  # type: ignore[arg-type]
        if self.family == "grid_s8":
            code = bits & 0xFF
            if code >= 0x80:
                code -= 0x100
            return F(code) * self.grid_step  # type: ignore[operator]
        raise ValueError(f"unknown format family {self.family!r}")

    def rounding_radius(self, x: F) -> F:
        """Public worst-case local rounding radius at exact value ``x``."""
        return self.round_exact(x).grid_step / 2


# ---------------------------------------------------------------------------
# Exact IEEE-like binary rounding (round to nearest, ties to even).
# ---------------------------------------------------------------------------
def _round_ieee(x: F, ebits: int, mbits: int) -> tuple[int, F, F]:
    if x == 0:
        return 0, F(0), F(0)
    sign = 1 if x < 0 else 0
    ax = abs(x)
    bias = 2 ** (ebits - 1) - 1

    e = math.floor(math.log2(float(ax)))
    while F(2) ** (e + 1) <= ax:
        e += 1
    while F(2) ** e > ax:
        e -= 1
    emin = 1 - bias

    def round_integer(q: F) -> int:
        qn = math.floor(q)
        rem = q - qn
        if rem > F(1, 2) or (rem == F(1, 2) and qn % 2 == 1):
            qn += 1
        return qn

    if e < emin:  # subnormal binade
        step = F(2) ** (emin - mbits)
        qn = round_integer(ax / step)
        if qn >= 2 ** mbits:  # rounding carried into the smallest normal
            e = emin
            step = F(2) ** (e - mbits)
            qn = round_integer(ax / step)
        field = 0 if e < emin else e + bias
        frac = qn if field == 0 else qn - 2 ** mbits
        value = F(qn) * step
    else:
        step = F(2) ** (e - mbits)
        qn = round_integer(ax / step)
        if qn == 2 ** (mbits + 1):  # carry into next binade
            e += 1
            step = F(2) ** (e - mbits)
            qn = 2 ** mbits
        field = e + bias
        if field >= 2**ebits - 1:
            raise OverflowError(f"{ebits}e{mbits} format overflow for {x}")
        frac = qn - 2 ** mbits
        value = F(qn) * step

    bits = (sign << (ebits + mbits)) | (field << mbits) | frac
    return bits, (-value if sign else value), step


def _decode_ieee(bits: int, ebits: int, mbits: int) -> F:
    sign = (bits >> (ebits + mbits)) & 1
    field = (bits >> mbits) & ((1 << ebits) - 1)
    frac = bits & ((1 << mbits) - 1)
    bias = 2 ** (ebits - 1) - 1
    if field == 0:
        value = F(frac, 2**mbits) * F(2) ** (1 - bias)
    else:
        value = (F(1) + F(frac, 2**mbits)) * F(2) ** (field - bias)
    return -value if sign else value


# ---------------------------------------------------------------------------
# Custom signed-8-bit grid format: stored code c in [-128,127], value c*step.
# Public rule: nearest grid point; ties round away from zero (configurable).
# ---------------------------------------------------------------------------
def _round_grid_s8(x: F, step: F, tie_mode: str, format_id: str) -> RoundResult:
    if step <= 0:
        raise ValueError("grid step must be positive")
    q = x / step
    if tie_mode == "away":
        # nearest code in integer code space; exact half ties go away from 0
        if q >= 0:
            qn = math.floor(q + F(1, 2))
        else:
            qn = -math.floor(abs(q) + F(1, 2))
    elif tie_mode == "rne":
        qn = math.floor(q)
        rem = q - qn
        if rem > F(1, 2) or (rem == F(1, 2) and qn % 2 == 1):
            qn += 1
    else:
        raise ValueError(tie_mode)
    if not -128 <= qn <= 127:
        raise OverflowError(f"{format_id} code overflow for {x}")
    bits = qn & 0xFF
    return RoundResult(bits, F(qn) * step, step, f"s8 grid step={step}, ties={tie_mode}")


# ---------------------------------------------------------------------------
# Registry of formats used by the work orders.
# ---------------------------------------------------------------------------
FP16_RNE = Format(
    format_id="fp16_rne",
    family="ieee",
    bytes_per_element=2,
    ebits=5,
    mbits=10,
    rule_description="IEEE-754 binary16 storage; round to nearest, ties to even on save/readback",
)

FP32_RNE = Format(
    format_id="fp32_rne",
    family="ieee",
    bytes_per_element=4,
    ebits=8,
    mbits=23,
    rule_description="IEEE-754 binary32 storage; round to nearest, ties to even on save/readback",
)

FP8_E4M3_RNE = Format(
    format_id="fp8_e4m3_rne",
    family="ieee",
    bytes_per_element=1,
    ebits=4,
    mbits=3,
    rule_description="OCP-style FP8 E4M3 finite grid (bias 7); round to nearest, ties to even",
)

Q8_STEP2_AWAY = Format(
    format_id="q8_s2_away",
    family="grid_s8",
    bytes_per_element=1,
    grid_step=F(2),
    tie_mode="away",
    rule_description="signed 8-bit fixed grid, stored value = code*2; nearest grid, ties away from zero",
)

Q8_STEP4_AWAY = Format(
    format_id="q8_s4_away",
    family="grid_s8",
    bytes_per_element=1,
    grid_step=F(4),
    tie_mode="away",
    rule_description="signed 8-bit fixed grid, stored value = code*4; nearest grid, ties away from zero",
)

REGISTRY: dict[str, Format] = {
    f.format_id: f
    for f in (FP16_RNE, FP32_RNE, FP8_E4M3_RNE, Q8_STEP2_AWAY, Q8_STEP4_AWAY)
}


def get_format(format_id: str) -> Format:
    try:
        return REGISTRY[format_id]
    except KeyError as exc:
        raise KeyError(f"unknown storage format {format_id!r}; known: {sorted(REGISTRY)}") from exc


def selfcheck_ieee_against_struct(trials: int = 20000, seed: int = 7) -> list[str]:
    """Cross-check exact RNE emulation against :mod:`struct` for fp16/fp32."""
    import random

    rng = random.Random(seed)
    messages = []
    for fmt, struct_fmt, maxv in (
        (FP16_RNE, "e", 65504),
        (FP32_RNE, "f", 3.4e38),
    ):
        bad = 0
        tested = 0
        for _ in range(trials):
            kind = rng.randrange(5)
            if kind == 0:
                x = F(rng.randint(-2000, 2000))
            elif kind == 1:
                x = F(rng.randint(-100000, 100000), rng.choice([2, 4, 8, 16, 1024, 65536]))
            elif kind == 2:
                x = F(rng.randint(-100, 100)) * F(2) ** rng.randint(-28, 12)
            elif kind == 3:
                x = F(rng.randint(-10**9, 10**9), rng.randint(1, 10**6))
            else:
                x = F(rng.randint(-10**12, 10**12), 2 ** rng.randint(1, 40))
            if abs(x) > maxv:
                continue
            tested += 1
            rr = fmt.round_exact(x)
            if fmt.decode(rr.bits) != rr.value:
                bad += 1
                continue
            ref = struct.unpack(struct_fmt, struct.pack(struct_fmt, float(x)))[0]
            if float(rr.value) != ref:
                bad += 1
        messages.append(f"{fmt.format_id}: {tested} exact round-trip/struct comparisons, mismatches={bad}")
        if bad:
            raise AssertionError(messages[-1])
    return messages


def fraction_json(x: F) -> dict:
    """Exact rational plus a compact decimal rendering for JSON reports."""
    return {"num": x.numerator, "den": x.denominator, "decimal": float(x)}


def fraction_display(x: F, digits: int = 9) -> str:
    if x.denominator == 1:
        return str(x.numerator)
    # exact finite decimal when denominator is a power of two (all formats here)
    d = x.denominator
    if d & (d - 1) == 0:
        scale = 1
        while scale < d:
            scale *= 10
        # render with up to `digits` fractional digits via rounding for display
        from decimal import Decimal, getcontext

        getcontext().prec = 40
        dec = Decimal(x.numerator) / Decimal(x.denominator)
        s = format(dec, f".{digits}f").rstrip("0").rstrip(".")
        return s
    return f"{x.numerator}/{x.denominator} ({float(x):.{digits}g})"
