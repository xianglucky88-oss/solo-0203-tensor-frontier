"""Run the postorder schedule and retain only live temporary values."""

from .kernel import contract
from .metering import Meter
from .report import Result
from .runtime import validate
from .schedule import operations


def run(network, executable):
    validate(network, executable)
    plan = executable.tree
    meter = Meter(executable.slots)
    values = {1 << i: tensor for i, tensor in enumerate(network.inputs)}
    for step in operations(plan):
        left, right = step.left, step.right
        meter.claim(step.mask, step.held)
        output = contract(
            network.sizes,
            step.axes,
            values[left.mask],
            None if right is None else values[right.mask],
        )
        for child in (left, right):
            if child is not None and child.held:
                del values[child.mask]
                meter.release(child.mask)
        values[step.mask] = output
    return Result(
        values[plan.mask],
        meter.peak,
        sum(len(x.values) for x in network.inputs),
        plan.work,
        tuple(meter.records),
    )
