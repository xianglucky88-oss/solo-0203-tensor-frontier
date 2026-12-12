"""Temporary resident-byte metering scoped to an execution endpoint.

Each scope (one device endpoint) gets its own :class:`ByteMeter`.  Original
inputs are owned by the caller and are never claimed here; every temporary
buffer produced by a stage, including saved handoff payloads and the readback
copies at both ends of a same-scope handoff, is claimed and released with an
explicit journal event.  The journal is the only source of the published peak
and can be replayed independently by an auditor.
"""

from dataclasses import dataclass, field


@dataclass
class ByteMeter:
    scope: str
    budget: int
    live: dict = field(default_factory=dict)
    occupied: int = 0
    peak: int = 0
    journal: list = field(default_factory=list)

    def _record(self, event, name, size, total):
        self.journal.append((event, name, size, total, self.scope))

    def claim(self, name, size):
        if not isinstance(size, int) or size <= 0:
            raise ValueError("claimed bytes must be a positive integer")
        if name in self.live:
            raise RuntimeError(f"buffer {name!r} is already live on {self.scope}")
        if self.occupied + size > self.budget:
            raise RuntimeError(
                f"scope {self.scope!r} byte budget {self.budget} exceeded: "
                f"{self.occupied}+{size}"
            )
        self.live[name] = size
        self.occupied += size
        self.peak = max(self.peak, self.occupied)
        self._record("claim", name, size, self.occupied)

    def release(self, name):
        if name not in self.live:
            raise RuntimeError(f"buffer {name!r} is not live on {self.scope}")
        size = self.live.pop(name)
        self.occupied -= size
        self._record("release", name, size, self.occupied)

    def snapshot(self):
        return {
            "scope": self.scope,
            "budget": self.budget,
            "peak": self.peak,
            "occupied": self.occupied,
            "live": dict(self.live),
            "journal": tuple(self.journal),
        }


def replay_byte_journal(rows, budget):
    """Rebuild a scope peak from journal rows; reject any malformed account."""
    meter = None
    for event, name, size, total, scope in rows:
        if meter is None:
            meter = ByteMeter(scope, budget)
        elif meter.scope != scope:
            raise ValueError("journal mixes execution scopes")
        if event == "claim":
            meter.claim(name, size)
        elif event == "release":
            meter.release(name)
        else:
            raise ValueError(f"unknown journal event {event!r}")
        if meter.occupied != total:
            raise ValueError("inconsistent live byte total")
    if meter is None:
        return 0, {}
    return meter.peak, dict(meter.live)
