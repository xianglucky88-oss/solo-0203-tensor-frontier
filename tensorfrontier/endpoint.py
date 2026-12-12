"""Execute one end's segments from its grants and leave receipts behind.

An end is handed the order, its own name, and the numerical payload of the
versions the order grants it; it may read nothing else.  For each sample and
each assigned segment it folds the segment's terms one at a time and contracts
them exactly, yielding a reading on the segment's sorted surviving axes.

Every temporary is journaled: readings finished earlier in the same sample
that are still waiting to be sent, fold intermediates (an older and a newer
one alive together), the new reading while the final intermediate is still
alive, and the reading itself until it is dispatched at the end of its sample.
A journal therefore stands alone: replay it to recover the extents, lifetimes
and peak of every temporary held while that reading was produced.
"""

from dataclasses import dataclass

from .accounting import end_jobs, job_plan
from .exact import contract, of_tensor
from .receipt import Readout, Receipt, replay_journal


class EndpointError(ValueError):
    """The end was handed inputs it may not read, or too few of them."""


@dataclass(frozen=True)
class EndRun:
    end: str
    receipts: tuple
    peak: int


class _Journal:
    def __init__(self):
        self.live = {}
        self.tick = 0
        self.events = []

    def claim(self, tag, extent):
        if tag in self.live:
            raise EndpointError(f"buffer {tag!r} claimed twice")
        self.tick += 1
        self.live[tag] = extent
        self.events.append(self._row("claim", tag, extent))

    def release(self, tag):
        if tag not in self.live:
            raise EndpointError(f"buffer {tag!r} released while not live")
        self.tick += 1
        extent = self.live.pop(tag)
        self.events.append(self._row("release", tag, extent))

    def _row(self, op, tag, extent):
        return {
            "op": op,
            "tag": tag,
            "extent": extent,
            "total": sum(self.live.values()),
            "tick": self.tick,
        }


def _payload(order, end_name, inputs):
    granted = {source.name: source for source in order.end(end_name).grants}
    supplied = dict(inputs)
    surplus = set(supplied) - set(granted)
    if surplus:
        raise EndpointError(f"inputs out of grant: {sorted(surplus)}")
    absent = set(granted) - set(supplied)
    if absent:
        raise EndpointError(f"granted inputs not supplied: {sorted(absent)}")
    available = {}
    for name, tensor in supplied.items():
        source = granted[name]
        if tensor.axes != source.axes or tensor.shape != source.shape:
            raise EndpointError(f"payload geometry disagrees for {name!r}")
        available[name] = of_tensor(tensor)
    return granted, available


def run_endpoint(order, end_name, inputs):
    end = order.end(end_name)
    granted, available = _payload(order, end_name, inputs)
    receipts = []
    peak = 0
    pending = []  # (tag, extent) of readings finished in this sample, unsent
    held = 0
    current = None
    for sample, segment_id in end_jobs(order, end.name):
        if sample.id != current:
            current = sample.id
            pending = []
            held = 0
        segment = sample.segment(segment_id)
        missing = [term for term in segment.terms if term not in available]
        if missing:
            raise EndpointError(
                f"segment {segment.id!r} needs ungranted terms {sorted(missing)}"
            )
        plan = job_plan(sample, segment)
        journal = _Journal()
        for tag, extent in pending:
            journal.claim(tag, extent)
        folds = []
        for stage, extent in plan.folds:
            tag = f"fold{stage}"
            journal.claim(tag, extent)
            folds.append(tag)
            if len(folds) > 1:
                journal.release(folds[-2])
        out_tag = "out"
        journal.claim(out_tag, plan.out)
        if folds:
            journal.release(folds[-1])
        axes = sample.reading_axes(segment)
        values = contract(
            sample.sizes(),
            axes,
            [available[term] for term in segment.terms],
            pinned=segment.selection(),
        )
        if len(values.values) != plan.out:
            raise EndpointError("segment reading extent disagrees with the order")
        for tag, _ in pending:
            journal.release(tag)
        measured, _spans = replay_journal(journal.events)
        if measured != held + plan.peak:
            raise EndpointError(
                f"segment {segment.id!r} journal peak {measured}"
                f" disagrees with geometry {held + plan.peak}"
            )
        journal.release(out_tag)
        if measured > end.budget:
            raise EndpointError(
                f"end {end.name!r} peak {measured} exceeds budget {end.budget}"
            )
        peak = max(peak, measured)
        receipts.append(
            Receipt(
                order.batch,
                order.digest(),
                end.name,
                sample.id,
                segment.id,
                tuple(Readout(term, granted[term].version) for term in segment.terms),
                axes,
                values,
                tuple(journal.events),
                measured,
            )
        )
        pending.append((f"held{len(pending)}", plan.out))
        held += plan.out
    return EndRun(end.name, tuple(receipts), peak)
