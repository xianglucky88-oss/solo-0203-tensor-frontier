"""Check delivered readings against a centralized contraction of the inputs.

The reference is the exact contraction of the fully recorded inputs over all
eliminated axes, computed without any segmentation or rounding.  The tolerance
policy follows the job's contract:

* a true zero reading must come back as exactly zero, with its sign preserved;
* a nonzero reading must keep its sign;
* normal (non-subnormal) nonzero readings agree to a relative error of at most
  one part in a billion;
* subnormal readings may differ by at most one minimum-spacing step.

Every failure is reported with the sample, the coordinate and both values.
"""

from dataclasses import dataclass
from math import inf, ulp

from .exact import ExactTensor, contract


RELATIVE = 1e-9


@dataclass(frozen=True)
class Mismatch:
    sample: str
    index: int
    expected: float
    observed: float
    kind: str

    def __str__(self):
        return (
            f"{self.kind}: sample={self.sample!r} index={self.index}"
            f" expected={self.expected!r} observed={self.observed!r}"
        )


@dataclass(frozen=True)
class Verdict:
    sample: str
    mismatches: tuple

    @property
    def ok(self):
        return not self.mismatches


def reference_reading(sample, tensors):
    """Exact centralized contraction of the recorded inputs in output order."""
    available = {name: ExactTensor.of(tensor) for name, tensor in tensors.items()}
    return contract(
        sample.sizes(),
        sample.output,
        [available[source.name] for source in sample.sources],
    )


def _is_subnormal(value):
    # Subnormals lie in (0, 2**-1022); the smallest normal is 2.2250738585072014e-308.
    return value != 0.0 and abs(value) < 2.2250738585072014e-308


def compare(sample, expected, observed):
    """Compare one exact reading with one delivered float reading."""
    if expected.shape != tuple(sample.out_shape()):
        raise ValueError("reference shape disagrees with the sample")
    problems = []
    for index, (exact, got) in enumerate(zip(expected.values, observed)):
        want = 0.0 if exact.sign() == 0 else exact.to_float()
        if want != want or want in (inf, -inf):
            raise OverflowError("reference reading is not representable")
        if exact.sign() == 0:
            if got != 0.0 or str(got).startswith("-"):
                problems.append(Mismatch(sample.id, index, 0.0, got, "true-zero"))
            continue
        if got == 0.0 or (got < 0.0) != (want < 0.0):
            problems.append(Mismatch(sample.id, index, want, got, "sign-or-zero"))
            continue
        if _is_subnormal(want):
            limit = ulp(want)
            if abs(got - want) > limit:
                problems.append(Mismatch(sample.id, index, want, got, "subnormal"))
            continue
        if abs(got - want) > RELATIVE * abs(want):
            problems.append(Mismatch(sample.id, index, want, got, "relative"))
    return Verdict(sample.id, tuple(problems))


def verify_batch(order, tensors_by_sample, delivery):
    """Verify every delivered reading of every sample of a batch."""
    verdicts = []
    by_sample = {reading.sample: reading for reading in delivery.readings}
    for sample in order.samples:
        if sample.id not in by_sample:
            raise ValueError(f"sample {sample.id!r} was not delivered")
        expected = reference_reading(sample, tensors_by_sample[sample.id])
        measured = by_sample[sample.id]
        verdicts.append(compare(sample, expected, measured.values))
    return tuple(verdicts)
