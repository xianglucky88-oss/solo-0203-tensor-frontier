"""Meter peak resident bytes for counting, witness verification and delivery."""

from dataclasses import dataclass, field
from sys import getsizeof


class ByteCapacityError(RuntimeError):
    def __init__(self, requested, available):
        self.requested = requested
        self.available = available
        super().__init__(
            f"byte budget exceeded: requested {requested} with {available} free"
        )


@dataclass(frozen=True)
class Ticket:
    label: str
    size: int


def measure(value):
    """Conservative logical resident size in bytes, shared by the meter and replay."""
    if isinstance(value, int):
        return getsizeof(value)
    if isinstance(value, str):
        return getsizeof(value)
    if isinstance(value, (tuple, list, frozenset, set)):
        return getsizeof(value) + sum(measure(item) for item in value)
    if isinstance(value, dict):
        return getsizeof(value) + sum(
            measure(key) + measure(item) for key, item in value.items()
        )
    if hasattr(value, "__dict__"):
        return getsizeof(value) + measure(vars(value))
    return getsizeof(value)


def _fast_size(value, cache):
    """Memoized variant used on the hot counting path; equivalent to measure()."""
    identity = id(value)
    cached = cache.get(identity)
    if cached is not None:
        return cached
    if isinstance(value, (tuple, list, frozenset, set)):
        size = getsizeof(value)
        for item in value:
            size += _fast_size(item, cache)
    elif isinstance(value, dict):
        size = getsizeof(value)
        for key, item in value.items():
            size += _fast_size(key, cache) + _fast_size(item, cache)
    elif hasattr(value, "__dict__") and not isinstance(value, (int, str, bytes)):
        size = getsizeof(value) + _fast_size(vars(value), cache)
    else:
        size = getsizeof(value)
    cache[identity] = size
    return size


@dataclass
class ByteMeter:
    budget: int
    occupied: int = 0
    peak: int = 0
    tickets: dict = field(default_factory=dict)
    journal: list = field(default_factory=list)
    _size_cache: dict = field(default_factory=dict, repr=False, compare=False)

    def __post_init__(self):
        if type(self.budget) is not int or self.budget < 0:
            raise ValueError("byte budget must be a nonnegative integer")

    def claim(self, label, value):
        if label in self.tickets:
            raise RuntimeError("duplicate byte reservation label")
        size = _fast_size(value, self._size_cache)
        if self.occupied + size > self.budget:
            raise ByteCapacityError(size, self.budget - self.occupied)
        self.tickets[label] = size
        self.occupied += size
        self.peak = max(self.peak, self.occupied)
        self.journal.append(("claim", label, size, self.occupied))
        return Ticket(label, size)

    def release(self, label):
        size = self.tickets.pop(label)
        self.occupied -= size
        self.journal.append(("release", label, size, self.occupied))

    def replay(self):
        return replay_byte_journal(self.journal)


def replay_byte_journal(rows):
    held, live, peak = {}, 0, 0
    for operation, label, size, total in rows:
        if operation == "claim" and label not in held and size > 0:
            held[label] = size
            live += size
        elif operation == "release" and held.get(label) == size:
            del held[label]
            live -= size
        else:
            raise ValueError("invalid byte journal event")
        if total != live:
            raise ValueError("inconsistent resident byte total")
        peak = max(peak, live)
    return peak, held
