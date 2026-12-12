"""Logical-element budget metering for a single duet endpoint.

The budget counts *logical elements held beyond the endpoint's own original
input slices*.  Original inputs owned by the endpoint are free; every new
intermediate buffer (chunk workspaces, accumulators, generated receipts that
have not been handed off yet) is claimed against the meter, and coexistence of
old and new intermediates is therefore reflected in the peak.

This is the same logical-slot model as :mod:`tensorfrontier.metering`: Python
heap behaviour is deliberately out of scope.
"""

from dataclasses import dataclass, field


class BudgetViolation(RuntimeError):
    """Raised when an endpoint needs more live elements than its cap."""

    def __init__(self, required, cap):
        super().__init__(f"logical-element budget violation: need {required}, cap {cap}")
        self.required = required
        self.cap = cap


@dataclass
class BudgetMeter:
    cap: int
    occupied: int = 0
    peak: int = 0
    _live: dict = field(default_factory=dict)
    journal: list = field(default_factory=list)

    def claim(self, tag, slots):
        """Claim ``slots`` elements under a unique buffer ``tag``."""
        if slots <= 0:
            raise ValueError("claimed slots must be positive")
        if tag in self._live:
            raise RuntimeError(f"buffer tag {tag!r} already live")
        required = self.occupied + slots
        if required > self.cap:
            self.journal.append(("reject", tag, slots, required))
            raise BudgetViolation(required, self.cap)
        self._live[tag] = slots
        self.occupied = required
        self.peak = max(self.peak, self.occupied)
        self.journal.append(("claim", tag, slots, self.occupied))

    def release(self, tag):
        if tag not in self._live:
            raise RuntimeError(f"buffer tag {tag!r} is not live")
        slots = self._live.pop(tag)
        self.occupied -= slots
        self.journal.append(("release", tag, slots, self.occupied))

    def snapshot(self):
        return {"occupied": self.occupied, "peak": self.peak, "cap": self.cap}
