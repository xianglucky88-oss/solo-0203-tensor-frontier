"""Immutable exact-count delivery with per-coordinate witnesses and factor versions."""

from dataclasses import dataclass

from .coordinates import indices


@dataclass(frozen=True)
class Delivery:
    request_id: str
    version: str
    axes: tuple
    shape: tuple
    counts: tuple
    witnesses: tuple
    factor_versions: tuple
    coverage: tuple
    temporary_peak_slots: int
    peak_bytes: int

    def coordinates(self, sizes):
        return indices(sizes, self.axes)

    def matches(self, request_id, version):
        return (
            self.request_id == request_id
            and self.version == version
            and tuple(name for name, _ in self.factor_versions)
            == tuple(name for name, _ in self.coverage)
        )
