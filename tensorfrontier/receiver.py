"""Reconstruct a batch from an order and the receipts the two ends left.

The receiver answers only to the order and to receipts; no end needs to be
online.  It

* validates every receipt against the order (batch, digest, end, sample,
  segment, input versions, reading axes),
* counts identical resubmissions once and reports conflicting resubmissions
  separately from incompatible input versions,
* names every segment that no receipt covers,
* replays each receipt's journal offline to recover the extents, lifetimes
  and peak of the temporaries that end held, and refuses a batch whose
  records are missing, disagree with the claimed peak, or exceed a budget,
* combines the exact segment readings (sum for a box layout, elementwise
  product for a split layout), permutes into the requested output order and
  rounds each reading once to binary64.

Readings are reported only from a batch whose issue list is empty.
"""

from dataclasses import dataclass
from itertools import product

from .accounting import job_plan, order_accounts, pending_before
from .exact import Exact, ExactTensor
from .receipt import JournalError, Receipt, replay_journal


CONFLICT = "conflicting-results"        # same coverage and versions, other values
VERSION = "incompatible-input-version"  # cited versions disagree
UNCOVERED = "uncovered-segment"
FOREIGN = "foreign-receipt"
MISSING = "missing-journal"
INCOMPLETE = "incomplete-journal"
PEAK = "peak-mismatch"
BUDGET = "budget-exceeded"
SHAPE = "shape-mismatch"
UNREPRESENTABLE = "unrepresentable-reading"

ISSUE_ORDER = (
    CONFLICT,
    VERSION,
    UNCOVERED,
    FOREIGN,
    MISSING,
    INCOMPLETE,
    PEAK,
    BUDGET,
    SHAPE,
    UNREPRESENTABLE,
)


@dataclass(frozen=True)
class Issue:
    code: str
    sample: str
    detail: str

    def __str__(self):
        return f"{self.code}: sample={self.sample!r} {self.detail}"


@dataclass(frozen=True)
class Reading:
    sample: str
    output: tuple
    shape: tuple
    values: tuple


@dataclass(frozen=True)
class Delivery:
    batch: str
    readings: tuple
    issues: tuple
    counted: tuple      # keys of receipts counted toward the batch
    duplicates: tuple   # keys of identical resubmissions ignored
    accounts: dict      # end name -> observed peak, geometry peak, budget

    @property
    def ok(self):
        return not self.issues and len(self.readings) > 0

    def reading(self, sample_id):
        for reading in self.readings:
            if reading.sample == sample_id:
                return reading
        raise KeyError(sample_id)

    def codes(self):
        return sorted({issue.code for issue in self.issues})

    def require(self):
        if not self.ok:
            raise ReceiptRejected(self.issues)
        return self


class ReceiptRejected(ValueError):
    def __init__(self, issues):
        self.issues = tuple(issues)
        lines = "; ".join(str(issue) for issue in issues)
        super().__init__(f"batch not delivered: {lines}")


def _structure(order, receipt):
    if receipt.batch != order.batch:
        return FOREIGN, f"batch {receipt.batch!r} != {order.batch!r}"
    if receipt.order != order.digest():
        return FOREIGN, "order digest does not match"
    try:
        end = order.end(receipt.end)
    except KeyError:
        return FOREIGN, f"unknown end {receipt.end!r}"
    try:
        sample = order.sample(receipt.sample)
    except KeyError:
        return FOREIGN, f"unknown sample {receipt.sample!r}"
    if receipt.segment not in end.segments:
        return FOREIGN, f"segment {receipt.segment!r} not assigned to {end.name!r}"
    if receipt.segment not in {segment.id for segment in sample.segments}:
        return FOREIGN, f"segment {receipt.segment!r} not part of sample"
    segment = sample.segment(receipt.segment)
    if [readout.name for readout in receipt.inputs] != list(segment.terms):
        return VERSION, "receipt cites inputs other than the segment terms"
    declared = sample.match()
    granted = {source.name: source.version for source in end.grants}
    for readout in receipt.inputs:
        source = declared.get(readout.name)
        if source is None or source.version != readout.version:
            return VERSION, f"{readout.name!r}/{readout.version!r} is not declared"
        if granted.get(readout.name) != readout.version:
            return VERSION, f"{readout.name!r} not granted at that version"
    if tuple(receipt.output) != sample.reading_axes(segment):
        return FOREIGN, "reading is not on the segment's declared axes"
    sizes = sample.sizes()
    if receipt.values.shape != tuple(sizes[axis] for axis in receipt.output):
        return SHAPE, "reading shape disagrees with its axes"
    return None, None


def _journal_issues(sample, segment, receipt, pending):
    if not receipt.journal:
        return [Issue(MISSING, sample.id, f"segment {segment.id!r} has no journal")], 0
    try:
        peak, spans = replay_journal(receipt.journal)
    except JournalError as exc:
        return [Issue(INCOMPLETE, sample.id, f"{segment.id!r}: {exc}")], 0
    plan = job_plan(sample, segment)
    expected = dict(plan.extents_by_tag())
    for index, extent in enumerate(pending):
        expected[f"held{index}"] = extent
    issues = []
    for tag, extent in sorted(expected.items()):
        if tag not in spans:
            issues.append(Issue(INCOMPLETE, sample.id, f"{segment.id!r} omits {tag!r}"))
            continue
        held, _, closed = spans[tag]
        if held != extent:
            issues.append(
                Issue(INCOMPLETE, sample.id, f"{segment.id!r} {tag!r} extent {held}!={extent}")
            )
        if closed is None:
            issues.append(Issue(INCOMPLETE, sample.id, f"{segment.id!r} {tag!r} unreleased"))
    for tag in sorted(set(spans) - set(expected)):
        issues.append(Issue(INCOMPLETE, sample.id, f"{segment.id!r} unaccounted {tag!r}"))
    if peak != receipt.peak:
        issues.append(
            Issue(PEAK, sample.id, f"{segment.id!r} journal peak {peak} != {receipt.peak}")
        )
    return issues, peak


def _classify(receipts):
    unique = {}
    duplicates = []
    conflicts = []
    for receipt in receipts:
        key = receipt.key
        previous = unique.get(key)
        if previous is None:
            unique[key] = receipt
            continue
        duplicates.append(key)
        if receipt.payload() == previous.payload():
            continue
        same_versions = sorted((r.name, r.version) for r in receipt.inputs) == sorted(
            (r.name, r.version) for r in previous.inputs
        )
        conflicts.append((CONFLICT if same_versions else VERSION, receipt))
    return unique, duplicates, conflicts


def deliver(order, receipts):
    receipts = tuple(receipts)
    for receipt in receipts:
        if not isinstance(receipt, Receipt):
            raise TypeError("deliveries carry receipts")
    unique, duplicates, conflicts = _classify(receipts)
    issues = []
    for code, receipt in conflicts:
        issues.append(
            Issue(code, receipt.sample, f"segment {receipt.segment!r} resubmitted differently")
        )

    accepted = {}
    for key, receipt in unique.items():
        code, detail = _structure(order, receipt)
        if code is not None:
            issues.append(Issue(code, receipt.sample, detail))
        else:
            accepted[key] = receipt

    expected = {
        (order.batch, end.name, sample.id, segment.id)
        for end in order.ends
        for sample in order.samples
        for segment in sample.segments
        if segment.id in end.segments
    }
    for key in sorted(expected - set(accepted)):
        issues.append(Issue(UNCOVERED, key[2], f"segment {key[3]!r} of end {key[1]!r}"))
    for key in sorted(set(accepted) - expected):
        issues.append(Issue(FOREIGN, key[2], f"unexpected segment {key[3]!r}"))

    geometry = order_accounts(order)
    accounts = {}
    for end in order.ends:
        observed = 0
        pendings = pending_before(order, end.name)
        position = 0
        for sample in order.samples:
            for segment_id in end.segments:
                if segment_id not in {segment.id for segment in sample.segments}:
                    continue
                segment = sample.segment(segment_id)
                receipt = accepted.get((order.batch, end.name, sample.id, segment_id))
                pending = pendings[position]
                position += 1
                if receipt is None:
                    continue
                found, peak = _journal_issues(sample, segment, receipt, pending)
                issues.extend(found)
                observed = max(observed, peak)
                if peak > end.budget:
                    issues.append(
                        Issue(
                            BUDGET,
                            sample.id,
                            f"end {end.name!r} peak {peak} exceeds budget {end.budget}",
                        )
                    )
        accounts[end.name] = {
            "peak": observed,
            "budget": end.budget,
            "expected_peak": geometry[end.name].peak,
        }
        if observed != geometry[end.name].peak:
            issues.append(
                Issue(
                    PEAK,
                    "*",
                    f"end {end.name!r} observed peak {observed}"
                    f" != geometry peak {geometry[end.name].peak}",
                )
            )

    readings = _assemble(order, accepted, issues)
    ordered = tuple(
        sorted(issues, key=lambda i: (ISSUE_ORDER.index(i.code), i.sample, i.detail))
    )
    return Delivery(
        order.batch,
        tuple(readings),
        ordered,
        tuple(sorted(accepted)),
        tuple(duplicates),
        accounts,
    )


# -- combination ---------------------------------------------------------
def _combine(sample, pieces):
    """Combine segment readings exactly, on the sorted union of their axes."""
    axes = sample.surviving()
    sizes = sample.sizes()
    shape = tuple(sizes[axis] for axis in axes)
    combined = []
    for key in product(*(range(size) for size in shape)):
        lookup = dict(zip(axes, key))
        terms = []
        for piece in pieces:
            coords = tuple(lookup[axis] for axis in piece.axes)
            terms.append(piece.values[_flat(piece, coords)])
        if sample.layout == "box":
            value = Exact.zero()
            for term in terms:
                value = value + term
        else:
            value = Exact.one()
            for term in terms:
                value = value * term
        combined.append(value)
    return ExactTensor(axes, shape, tuple(combined))


def _flat(tensor, coords):
    flat = 0
    for size, coord in zip(tensor.shape, coords):
        flat = flat * size + coord
    return flat


def _reorder(tensor, output):
    axes = tensor.axes
    shape = tuple(tensor.shape[axes.index(axis)] for axis in output)
    values = []
    for key in product(*(range(size) for size in shape)):
        lookup = dict(zip(output, key))
        coords = tuple(lookup[axis] for axis in axes)
        values.append(tensor.values[_flat(tensor, coords)])
    return ExactTensor(output, shape, tuple(values))


def _assemble(order, accepted, issues):
    readings = []
    for sample in order.samples:
        pieces = []
        usable = True
        for segment in sample.segments:
            matching = [
                receipt
                for key, receipt in accepted.items()
                if key[2] == sample.id and key[3] == segment.id
            ]
            if not matching:
                usable = False
                continue
            values = matching[0].values
            if any(receipt.values != values for receipt in matching):
                usable = False
                issues.append(
                    Issue(CONFLICT, sample.id, f"segment {segment.id!r} disagrees across ends")
                )
                continue
            pieces.append(values)
        if not usable or not pieces:
            continue
        combined = _combine(sample, pieces)
        final = _reorder(combined, sample.output)
        rounded = []
        for value in final.values:
            try:
                rounded.append(reading_float(value))
            except OverflowError:
                issues.append(
                    Issue(UNREPRESENTABLE, sample.id, "reading exceeds the binary64 range")
                )
                usable = False
                break
        if usable:
            readings.append(Reading(sample.id, sample.output, final.shape, tuple(rounded)))
    return readings


def reading_float(value):
    """Round an exact reading once to binary64, keeping its sign and true zero."""
    if value.sign() == 0:
        return 0.0
    result = value.to_float()
    if result in (float("inf"), float("-inf")):
        raise OverflowError("reading exceeds the binary64 range")
    return result
