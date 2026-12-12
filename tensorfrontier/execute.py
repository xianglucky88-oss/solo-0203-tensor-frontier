"""Run the postorder schedule and retain only live temporary values."""

from .kernel import contract
from .metering import Meter
from .report import Result
from .runtime import validate
from .scaled import ScaledTensor, to_tensor
from .schedule import operations


def advance(network, steps, values, meter):
    """Execute schedule steps, claiming and releasing temporary slots."""
    for step in steps:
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


def deliver(network, plan, value, meter):
    """Publish the final tensor and the resource ledger."""
    if isinstance(value, ScaledTensor):
        value = to_tensor(value)
    return Result(
        value,
        meter.peak,
        sum(len(x.values) for x in network.inputs),
        plan.work,
        tuple(meter.records),
    )


def run(network, executable):
    validate(network, executable)
    plan = executable.tree
    meter = Meter(executable.slots)
    values = {1 << i: tensor for i, tensor in enumerate(network.inputs)}
    advance(network, operations(plan), values, meter)
    return deliver(network, plan, values[plan.mask], meter)
