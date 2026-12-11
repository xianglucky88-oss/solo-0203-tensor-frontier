"""Compile operand geometry into an immutable labeled tensor network."""

from dataclasses import dataclass
from types import MappingProxyType

from .binding import signature
from .dimensions import collect
from .output import validate


@dataclass(frozen=True)
class Network:
    inputs: tuple
    output: tuple
    sizes: object
    binding: tuple

    @property
    def full(self):
        return (1 << len(self.inputs)) - 1


def compile(inputs, output):
    inputs = tuple(inputs)
    if not 1 <= len(inputs) <= 8:
        raise ValueError("planner supports between one and eight operands")
    sizes = MappingProxyType(collect(inputs))
    output = validate(output, sizes)
    return Network(inputs, output, sizes, signature(inputs, output))
