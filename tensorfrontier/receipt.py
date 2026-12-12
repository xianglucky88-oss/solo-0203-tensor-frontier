"""Receipts an end leaves behind, and their offline resource verification.

A receipt is the only artifact an end hands back.  It binds one sample's one
segment to the order digest, the end, the input versions actually read and the
requested output-axis order, and carries the segment reading as exact values.

Each receipt also carries an allocation journal.  Every temporary the end held
is recorded as a claim of a named buffer with its extent and a monotonically
increasing tick, and a matching release whose tick closes the buffer's
lifetime.  The journal is enough to recompute, offline, the largest number of
temporary numeric elements the end held at one instant; the receiver never
needs the end to be online to check its resource use.  Input buffers are not
temporaries and are never claimed.
"""

from dataclasses import dataclass
from hashlib import sha256
import json

from .exact import ExactTensor


KINDS = ("segment", "shared")


@dataclass(frozen=True)
class Readout:
    """A versioned input actually read by an end."""

    name: str
    version: str

    def encode(self):
        return {"name": self.name, "version": self.version}

    @classmethod
    def decode(cls, payload):
        return cls(payload["name"], payload["version"])


def _fingerprint(payload):
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return sha256(blob.encode()).hexdigest()


class JournalError(ValueError):
    """The allocation journal is malformed or contradicts its claimed peak."""


def replay_journal(events, *, budget=None):
    """Recompute live extents, lifetimes and the peak from a journal.

    Returns ``(peak, spans)`` where ``spans`` maps each temporary tag to
    ``(extent, claim_tick, release_tick_or_None)``.  Raises :class:`JournalError`
    on any malformed or inconsistent event, and refuses a peak above ``budget``.
    """
    live = {}
    spans = {}
    total = 0
    peak = 0
    last_tick = -1
    for event in events:
        if set(event) != {"op", "tag", "extent", "total", "tick"}:
            raise JournalError("journal event is missing fields")
        op, tag, extent, declared_total, tick = (
            event["op"],
            event["tag"],
            event["extent"],
            event["total"],
            event["tick"],
        )
        if not isinstance(tag, str) or not tag:
            raise JournalError("journal tags must be nonempty strings")
        if type(extent) is not int or extent < 1:
            raise JournalError("journal extents must be positive integers")
        if type(tick) is not int or type(declared_total) is not int:
            raise JournalError("journal ticks and totals must be integers")
        if tick <= last_tick:
            raise JournalError("journal ticks must strictly increase")
        last_tick = tick
        if op == "claim":
            if tag in live:
                raise JournalError(f"buffer {tag!r} claimed twice")
            live[tag] = (extent, tick)
            total += extent
            spans[tag] = (extent, tick, None)
        elif op == "release":
            if tag not in live:
                raise JournalError(f"buffer {tag!r} released while not live")
            held, since = live.pop(tag)
            if held != extent:
                raise JournalError(f"buffer {tag!r} released with a different extent")
            total -= extent
            spans[tag] = (held, since, tick)
        else:
            raise JournalError(f"unknown journal operation {op!r}")
        if declared_total != total:
            raise JournalError("journal total disagrees with live extents")
        peak = max(peak, total)
    if budget is not None and peak > budget:
        raise JournalError(f"temporary peak {peak} exceeds budget {budget}")
    return peak, spans


@dataclass(frozen=True)
class Receipt:
    """One end's result for one sample's one segment."""

    batch: str
    order: str
    end: str
    sample: str
    segment: str
    inputs: tuple
    output: tuple
    values: object
    journal: tuple
    peak: int

    def __post_init__(self):
        object.__setattr__(self, "inputs", tuple(self.inputs))
        object.__setattr__(self, "output", tuple(self.output))
        object.__setattr__(self, "journal", tuple(self.journal))
        if not isinstance(self.values, ExactTensor):
            raise ValueError("receipts must carry exact segment readings")
        if type(self.peak) is not int or self.peak < 0:
            raise ValueError("receipt peaks must be nonnegative integers")
        if len({readout.name for readout in self.inputs}) != len(self.inputs):
            raise ValueError("receipt input names must be distinct")
        if tuple(self.values.axes) != self.output:
            raise ValueError("receipt readings must already be in output order")

    @property
    def key(self):
        return (self.batch, self.end, self.sample, self.segment)

    def peak_from_journal(self):
        return replay_journal(self.journal)

    def payload(self):
        return {
            "batch": self.batch,
            "order": self.order,
            "end": self.end,
            "sample": self.sample,
            "segment": self.segment,
            "inputs": [readout.encode() for readout in self.inputs],
            "output": list(self.output),
            "values": self.values.encode(),
            "journal": [dict(event) for event in self.journal],
            "peak": self.peak,
        }

    def digest(self):
        return _fingerprint(self.payload())

    def encode(self):
        payload = self.payload()
        payload["digest"] = self.digest()
        return payload

    @classmethod
    def decode(cls, payload):
        body = {key: value for key, value in payload.items() if key != "digest"}
        if payload.get("digest") != _fingerprint(body):
            raise ValueError("receipt digest does not match its contents")
        return cls(
            payload["batch"],
            payload["order"],
            payload["end"],
            payload["sample"],
            payload["segment"],
            tuple(Readout.decode(item) for item in payload["inputs"]),
            tuple(payload["output"]),
            ExactTensor.decode(payload["values"]),
            tuple(dict(event) for event in payload["journal"]),
            payload["peak"],
        )
