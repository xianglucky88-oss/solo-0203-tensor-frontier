"""Assemble versioned factor shards and account for stale, missing and conflicting pieces."""

from dataclasses import dataclass, field

from .factors import Factor
from .shards import layout_span

STALE = "stale"
CONFLICT = "conflict"
MISSING = "missing"
DUPLICATE = "duplicate"
COMPLETE = "complete"


def _partitions_volume(factor, shards):
    """True when the shard slices are disjoint and jointly cover every coordinate."""
    shards = tuple(shards)
    split_axes = {shard.slice_axis for shard in shards}
    if len(split_axes) != 1:
        return False
    split_axis = next(iter(split_axes))
    if split_axis is None:
        return len(shards) == 1 and shards[0].slice_range == (
            0,
            factor.volume,
        )
    if split_axis not in factor.axes:
        return False
    extent = factor.shape[factor.axes.index(split_axis)]
    ranges = sorted(shard.slice_range for shard in shards)
    cursor = 0
    for low, high in ranges:
        if low != cursor or high <= low or high > extent:
            return False
        cursor = high
    return cursor == extent


@dataclass(frozen=True)
class FactorReceipt:
    factor: str
    status: str
    version: object
    expected_version: str
    pieces_seen: int
    piece_count: object
    duplicates: int
    details: str


@dataclass
class _State:
    version: str
    piece_count: object = None
    pieces: dict = field(default_factory=dict)
    duplicates: int = 0


class Assembler:
    def __init__(self, geometry, expected_version):
        self.geometry = tuple(geometry)
        self.expected_version = expected_version
        self._by_name = {factor.name: factor for factor in geometry}
        self._states = {factor.name: _State(expected_version) for factor in geometry}
        self.events = []

    def _record(self, shard, status, details=""):
        receipt = FactorReceipt(
            shard.factor,
            status,
            shard.version,
            self.expected_version,
            0,
            shard.piece_count,
            0,
            details,
        )
        self.events.append(receipt)
        return receipt

    def ingest(self, shard):
        factor = self._by_name.get(shard.factor)
        if factor is None:
            return self._record(shard, CONFLICT, "unknown factor name")
        if shard.axes != factor.axes or shard.shape != factor.shape:
            return self._record(shard, CONFLICT, "shard geometry mismatch")
        if shard.version != self.expected_version:
            return self._record(shard, STALE, "version is not the pinned factor version")
        state = self._states[shard.factor]
        if state.piece_count is not None and shard.piece_count != state.piece_count:
            return self._record(shard, CONFLICT, "piece_count disagrees with same version")
        if not 0 <= shard.piece < shard.piece_count:
            return self._record(shard, CONFLICT, "piece index outside piece_count")
        for point in shard.tuples:
            if not shard.owns(point):
                return self._record(shard, CONFLICT, "tuple outside the declared shard slice")
        if shard.piece in state.pieces:
            previous = state.pieces[shard.piece]
            if previous != shard:
                return self._record(shard, CONFLICT, "same piece resends different payload")
            state.duplicates += 1
            receipt = FactorReceipt(
                shard.factor,
                DUPLICATE,
                shard.version,
                self.expected_version,
                len(state.pieces),
                shard.piece_count,
                state.duplicates,
                "identical shard resend counted once",
            )
            self.events.append(receipt)
            return receipt
        state.piece_count = shard.piece_count
        state.pieces[shard.piece] = shard
        receipt = FactorReceipt(
            shard.factor,
            COMPLETE,
            shard.version,
            self.expected_version,
            len(state.pieces),
            shard.piece_count,
            state.duplicates,
            "accepted",
        )
        self.events.append(receipt)
        return receipt

    def factor_status(self, name):
        state = self._states[name]
        factor = self._by_name[name]
        if state.piece_count is None or not state.pieces:
            return FactorReceipt(
                name, MISSING, None, self.expected_version, 0, None, 0, "no shard received"
            )
        if len(state.pieces) < state.piece_count:
            return FactorReceipt(
                name,
                MISSING,
                state.version,
                self.expected_version,
                len(state.pieces),
                state.piece_count,
                state.duplicates,
                "same version still missing pieces",
            )
        covered = sum(layout_span(shard) for shard in state.pieces.values())
        if covered != factor.volume or not _partitions_volume(
            factor, state.pieces.values()
        ):
            return FactorReceipt(
                name,
                CONFLICT,
                state.version,
                self.expected_version,
                len(state.pieces),
                state.piece_count,
                state.duplicates,
                "shards do not partition every factor coordinate",
            )
        return FactorReceipt(
            name,
            COMPLETE,
            state.version,
            self.expected_version,
            len(state.pieces),
            state.piece_count,
            state.duplicates,
            "all pieces present once",
        )

    def receipts(self):
        return tuple(self.factor_status(name) for name in self._states)

    def finalize(self):
        receipts = self.receipts()
        problems = [receipt for receipt in receipts if receipt.status != COMPLETE]
        if problems:
            missing = [r.factor for r in problems if r.status == MISSING]
            conflicts = [r.factor for r in problems if r.status == CONFLICT]
            return None, problems, missing, conflicts
        factors = []
        for factor in self.geometry:
            state = self._states[factor.name]
            allowed = []
            for piece in sorted(state.pieces):
                allowed.extend(state.pieces[piece].tuples)
            rebuilt = Factor(factor.name, factor.axes, factor.shape, tuple(allowed))
            if rebuilt.members != factor.members:
                return None, (
                    FactorReceipt(
                        factor.name,
                        CONFLICT,
                        state.version,
                        self.expected_version,
                        len(state.pieces),
                        state.piece_count,
                        state.duplicates,
                        "reassembled tuples disagree with the pinned factor",
                    ),
                ), [], [factor.name]
            factors.append(rebuilt)
        return tuple(factors), receipts, [], []
