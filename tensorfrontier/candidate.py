"""Represent the immutable execution tree and summarized costs."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Plan:
    mask: int
    axes: tuple
    work: int
    peak: int
    held: int
    left: object = None
    right: object = None
