"""Hand a partially executed plan to a receiver that finishes the rest.

The operator on duty runs the plan through a designated operator (a plan
step identified by the operand subset it materializes) and packs a
handover artifact. The artifact carries only what the remaining steps
need: the intermediates still live at the boundary, the allocation
journal so far, and a version stamp of every original input. The full
original inputs are never handover content; the receiver holds its own
same-version copies. ``resume`` accepts the received bytes against the
work-order byte limit, rejects missing pieces and input-version drift
with distinct errors, and continues along the original plan without
re-executing completed steps.
"""

import hashlib
import json
import struct
from dataclasses import dataclass

from .execute import advance, deliver
from .metering import Meter
from .runtime import validate
from .scaled import Scaled, ScaledTensor
from .schedule import operations


class HandoverError(ValueError):
    """Base class for handover acceptance failures."""


class IncompleteHandoverError(HandoverError):
    """The payload is missing pieces the remaining steps require."""


class InputVersionError(HandoverError):
    """The receiver's inputs differ from the stamped input version."""


class QuotaExceededError(HandoverError):
    """The received payload exceeds the work-order byte limit."""


def _stamp(tensor):
    """Version one original input by its geometry and exact payload."""
    digest = hashlib.sha256()
    for axis in tensor.axes:
        digest.update(axis.encode("utf-8"))
        digest.update(b"\0")
    digest.update(struct.pack(f">{len(tensor.shape)}q", *tensor.shape))
    digest.update(struct.pack(f">{len(tensor.values)}d", *tensor.values))
    return digest.hexdigest()


def _hex(mantissa):
    return format(mantissa, "x") if mantissa >= 0 else f"-{format(-mantissa, 'x')}"


def _unhex(text):
    if not isinstance(text, str) or not text:
        raise ValueError("invalid mantissa")
    return int(text, 16)


@dataclass(frozen=True)
class Handover:
    """Live state checkpointed after a designated operator completes.

    ``structure`` and ``versions`` bind the artifact to one network and
    one input version; ``mask`` is the last completed operator; ``live``
    holds the intermediates not yet released; ``journal``, ``occupied``
    and ``peak`` are the resource receipt of the completed prefix.
    """

    structure: tuple
    mask: int
    versions: tuple
    live: tuple
    journal: tuple
    occupied: int
    peak: int

    def pack(self):
        """Serialize to canonical bytes for transfer and byte accounting."""
        payload = {
            "structure": [
                [[list(axes), list(shape)] for axes, shape in self.structure[0]],
                list(self.structure[1]),
            ],
            "mask": self.mask,
            "versions": list(self.versions),
            "live": [
                {
                    "mask": mask,
                    "axes": list(tensor.axes),
                    "shape": list(tensor.shape),
                    "mantissas": [_hex(term.mantissa) for term in tensor.terms],
                    "exponents": [term.exponent for term in tensor.terms],
                }
                for mask, tensor in self.live
            ],
            "journal": [list(record) for record in self.journal],
            "occupied": self.occupied,
            "peak": self.peak,
        }
        return json.dumps(payload, separators=(",", ":"), sort_keys=True).encode(
            "utf-8"
        )

    @staticmethod
    def unpack(data):
        """Rebuild an artifact from received bytes."""
        try:
            payload = json.loads(data)
            inputs, output = payload["structure"]
            structure = (
                tuple((tuple(axes), tuple(shape)) for axes, shape in inputs),
                tuple(output),
            )
            live = []
            for entry in payload["live"]:
                mantissas = entry["mantissas"]
                exponents = entry["exponents"]
                if len(mantissas) != len(exponents):
                    raise ValueError("mantissa and exponent counts differ")
                live.append(
                    (
                        entry["mask"],
                        ScaledTensor(
                            tuple(entry["axes"]),
                            tuple(entry["shape"]),
                            tuple(
                                Scaled(_unhex(mantissa), exponent)
                                for mantissa, exponent in zip(mantissas, exponents)
                            ),
                        ),
                    )
                )
            journal = tuple(
                (operation, mask, slots, occupied)
                for operation, mask, slots, occupied in payload["journal"]
            )
            artifact = Handover(
                structure,
                payload["mask"],
                tuple(payload["versions"]),
                tuple(live),
                journal,
                payload["occupied"],
                payload["peak"],
            )
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            raise IncompleteHandoverError("handover payload is incomplete") from exc
        _review(artifact)
        return artifact


def _review(artifact):
    """Reject malformed fields before any plan accounting happens."""
    if type(artifact.mask) is not int or artifact.mask < 1:
        raise IncompleteHandoverError("invalid handover step")
    if type(artifact.occupied) is not int or artifact.occupied < 0:
        raise IncompleteHandoverError("invalid live slot count")
    if type(artifact.peak) is not int or artifact.peak < artifact.occupied:
        raise IncompleteHandoverError("invalid peak slot count")
    hexdigits = frozenset("0123456789abcdef")
    if any(
        not isinstance(version, str)
        or len(version) != 64
        or frozenset(version) - hexdigits
        for version in artifact.versions
    ):
        raise IncompleteHandoverError("invalid input version stamps")
    masks = [mask for mask, _ in artifact.live]
    if (
        any(type(mask) is not int or mask < 1 for mask in masks)
        or len(set(masks)) != len(masks)
    ):
        raise IncompleteHandoverError("invalid live intermediates")
    for record in artifact.journal:
        if (
            len(record) != 4
            or record[0] not in ("claim", "release")
            or any(type(field) is not int for field in record[1:])
        ):
            raise IncompleteHandoverError("invalid allocation journal event")


def handover(network, executable, mask):
    """Run through the designated operator and checkpoint the live state.

    ``mask`` identifies the operator by the operand subset it combines.
    The returned artifact, together with same-version original inputs and
    the original plan, is everything a receiver needs to continue.
    """
    validate(network, executable)
    if type(mask) is not int:
        raise ValueError("designated step must be an integer operand mask")
    plan = executable.tree
    schedule = tuple(operations(plan))
    stops = {step.mask: index for index, step in enumerate(schedule)}
    if mask not in stops:
        raise ValueError("designated step is not an operator of this plan")
    stop = stops[mask]
    meter = Meter(executable.slots)
    values = {1 << i: tensor for i, tensor in enumerate(network.inputs)}
    advance(network, schedule[: stop + 1], values, meter)
    produced = {step.mask for step in schedule[: stop + 1]}
    live = tuple((held, values[held]) for held in sorted(produced) if held in values)
    return Handover(
        network.binding,
        mask,
        tuple(_stamp(tensor) for tensor in network.inputs),
        live,
        tuple(meter.records),
        meter.occupied,
        meter.peak,
    )


def resume(network, executable, payload, *, limit=None):
    """Accept a handover payload and finish the remaining operators.

    Acceptance checks the received byte count against the work-order
    ``limit`` first, then rejects missing pieces and input-version drift
    with distinct errors. Completed steps are not re-executed and
    intermediates released before the boundary are never requested again.
    """
    if isinstance(payload, Handover):
        payload = payload.pack()
    if isinstance(payload, (bytearray, memoryview)):
        payload = bytes(payload)
    if not isinstance(payload, bytes):
        raise TypeError("handover payload must be received as bytes")
    if limit is not None:
        if type(limit) is not int or limit < 0:
            raise ValueError("work-order byte limit must be a nonnegative integer")
        if len(payload) > limit:
            raise QuotaExceededError(
                f"received {len(payload)} bytes against a work-order limit of {limit}"
            )
    artifact = Handover.unpack(payload)
    validate(network, executable)
    if artifact.structure != network.binding:
        raise HandoverError("handover does not match this network structure")
    if artifact.versions != tuple(_stamp(tensor) for tensor in network.inputs):
        raise InputVersionError("original inputs differ from the stamped version")
    plan = executable.tree
    schedule = tuple(operations(plan))
    stops = {step.mask: index for index, step in enumerate(schedule)}
    if artifact.mask not in stops:
        raise HandoverError("handover step is not an operator of this plan")
    stop = stops[artifact.mask]
    prefix = schedule[: stop + 1]
    produced = {step.mask for step in prefix}
    released = {
        child.mask
        for step in prefix
        for child in (step.left, step.right)
        if child is not None and child.held
    }
    expected = sorted(produced - released)
    received = sorted(mask for mask, _ in artifact.live)
    if received != expected:
        missing = tuple(mask for mask in expected if mask not in received)
        raise IncompleteHandoverError(f"missing live intermediates {missing}")
    steps = {step.mask: step for step in prefix}
    for mask, tensor in artifact.live:
        step = steps[mask]
        if tensor.axes != step.axes or tensor.shape != tuple(
            network.sizes[axis] for axis in step.axes
        ):
            raise IncompleteHandoverError("live intermediate geometry mismatch")
    meter = Meter(executable.slots)
    for step in prefix:
        meter.claim(step.mask, step.held)
        for child in (step.left, step.right):
            if child is not None and child.held:
                meter.release(child.mask)
    if (
        tuple(meter.records) != artifact.journal
        or meter.occupied != artifact.occupied
        or meter.peak != artifact.peak
    ):
        raise IncompleteHandoverError("handover ledger does not match the plan")
    values = {1 << i: tensor for i, tensor in enumerate(network.inputs)}
    values.update(artifact.live)
    advance(network, schedule[stop + 1 :], values, meter)
    return deliver(network, plan, values[plan.mask], meter)
