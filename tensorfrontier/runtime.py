"""Carry a validated plan with a stable external shape binding."""

from dataclasses import dataclass

from .select import choose
from .validate import require


@dataclass(frozen=True)
class Executable:
    structure: tuple
    tree: object
    slots: int


def bind(network, budget):
    return Executable(network.binding, choose(network, budget), budget)


def validate(network, executable):
    if (
        network.binding != executable.structure
        or executable.slots < executable.tree.peak
    ):
        raise ValueError("execution binding or budget mismatch")
    require(network, executable.tree)
