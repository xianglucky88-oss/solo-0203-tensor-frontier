"""Construct a result through the public network-to-execution path."""

from .execute import run
from .network import compile
from .runtime import bind


def sum_product(inputs, output, budget):
    network = compile(inputs, output)
    return run(network, bind(network, budget))
