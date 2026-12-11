"""Publish the tensor and resource ledger as separate immutable values."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Result:
    tensor: object
    temporary_peak: int
    input_slots: int
    work: int
    journal: tuple
