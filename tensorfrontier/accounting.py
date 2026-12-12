"""Model an end's temporary occupancy from order geometry alone.

The account is derivable without any receipt.  A segment is folded one term
at a time, so at a given instant an end may hold the older intermediate and
the newer one together, then the finished reading while the last intermediate
is still alive, and finally the reading itself while it waits to be sent.  The
reading is sent as soon as the segment is done.

The peak is the largest number of numeric elements held at one instant outside
the original inputs.  Each variable named here is modelled from the order's
geometry, so the receiver can check an end's claim without the end online.
"""

from dataclasses import dataclass
from math import prod


def _size(sample, axes):
    sizes = sample.sizes()
    return prod(sizes[axis] for axis in axes)


def fold_extents(sample, segment):
    """Extents of the live partial after folding each term in turn.

    A box pins every eliminated axis to the segment's selected index values, so
    the live partial spans only those values, not the axis's full extent.
    """
    known = sample.match()
    sizes = sample.sizes()
    selection = segment.selection()
    union = set()
    extents = []

    def span(axis):
        return len(selection[axis]) if axis in selection else sizes[axis]

    for name in segment.terms:
        union.update(known[name].axes)
        extents.append(prod(span(axis) for axis in union))
    return tuple(extents)


def out_extent(sample, segment):
    return _size(sample, sample.reading_axes(segment))


@dataclass(frozen=True)
class JobPlan:
    """The temporary schedule for one (sample, segment) at one end."""

    sample: str
    segment: str
    terms: tuple
    folds: tuple  # ((stage, extent), ...) fold temporaries, stage >= 2
    out: int
    peak: int

    def extents_by_tag(self):
        table = {f"fold{stage}": extent for stage, extent in self.folds}
        table["out"] = self.out
        return table


def job_plan(sample, segment):
    extents = fold_extents(sample, segment)
    folds = tuple(
        (index, extent) for index, extent in enumerate(extents[1:], start=2)
    )
    out = out_extent(sample, segment)
    peak = out
    previous = None
    for _, extent in folds:
        peak = max(peak, extent if previous is None else previous + extent)
        previous = extent
    if folds:
        peak = max(peak, folds[-1][1] + out)
    return JobPlan(sample.id, segment.id, segment.terms, folds, out, peak)


@dataclass(frozen=True)
class EndAccount:
    end: str
    peak: int
    budget: int
    jobs: tuple  # (sample, segment, JobPlan, carried extent, live extent)

    @property
    def fits(self):
        return self.peak <= self.budget


def end_jobs(order, end_name):
    """The (sample, segment_id) jobs an end owns, in processing order."""
    owned = set(order.end(end_name).segments)
    return [
        (sample, segment.id)
        for sample in order.samples
        for segment in sample.segments
        if segment.id in owned
    ]


def pending_before(order, end_name):
    """Extents of readings finished earlier in the same sample, still unsent.

    A reading is handed back at the end of its sample, so while a segment of
    that sample is being folded, the completed readings of the sample's earlier
    segments remain live and count toward the peak.
    """
    owned = set(order.end(end_name).segments)
    result = []
    for sample in order.samples:
        pending = []
        for segment in sample.segments:
            if segment.id not in owned:
                pending = []  # segment belongs to the other end
                continue
            result.append(tuple(pending))
            pending.append(out_extent(sample, segment))
    return tuple(result)


def end_account(order, end_name):
    end = order.end(end_name)
    peak = 0
    jobs = []
    pendings = pending_before(order, end_name)
    for (sample, segment_id), pending in zip(end_jobs(order, end_name), pendings):
        plan = job_plan(sample, sample.segment(segment_id))
        carried = sum(pending)
        live = carried + plan.peak
        peak = max(peak, live)
        jobs.append((sample.id, segment_id, plan, carried, live))
    return EndAccount(end_name, peak, end.budget, tuple(jobs))


def order_accounts(order):
    return {end.name: end_account(order, end.name) for end in order.ends}
