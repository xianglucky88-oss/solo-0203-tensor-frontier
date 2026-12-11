"""Track live temporary buffers separately from externally owned input slots."""

from dataclasses import dataclass, field


@dataclass
class Meter:
    budget: int
    live: dict = field(default_factory=dict)
    occupied: int = 0
    peak: int = 0
    records: list = field(default_factory=list)

    def claim(self, mask, slots):
        if mask in self.live or self.occupied + slots > self.budget:
            raise RuntimeError("illegal temporary allocation")
        self.live[mask] = slots
        self.occupied += slots
        self.peak = max(self.peak, self.occupied)
        self.records.append(("claim", mask, slots, self.occupied))

    def release(self, mask):
        slots = self.live.pop(mask)
        self.occupied -= slots
        self.records.append(("release", mask, slots, self.occupied))
