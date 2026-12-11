"""Account for reducing or permuting a single input."""

from .candidate import Plan
from .volume import slots


def plan(network):
    operand = network.inputs[0]
    leaf = Plan(1, operand.axes, 0, 0, 0)
    if operand.axes == network.output:
        return leaf
    output_slots = slots(network, network.output)
    return Plan(
        1,
        network.output,
        slots(network, operand.axes),
        output_slots,
        output_slots,
        leaf,
    )
