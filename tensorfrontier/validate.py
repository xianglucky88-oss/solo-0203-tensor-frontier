"""Recompute structural and numeric plan invariants before execution."""

from .boundary import axes_for
from .candidate import Plan
from .cost import contract
from .unary import plan as unary


def require(network, plan):
    if len(network.inputs) == 1:
        if plan != unary(network):
            raise ValueError("invalid single-operand plan")
        return
    boundaries = axes_for(network)

    def inspect(node):
        if node.mask not in boundaries or node.axes != boundaries[node.mask]:
            raise ValueError("invalid subset or label boundary")
        if node.mask.bit_count() == 1:
            if node != Plan(node.mask, node.axes, 0, 0, 0):
                raise ValueError("invalid input leaf")
            return
        left, right = node.left, node.right
        if (
            left is None
            or right is None
            or left.mask & right.mask
            or (left.mask | right.mask) != node.mask
        ):
            raise ValueError("invalid plan dependencies")
        inspect(left)
        inspect(right)
        if node != contract(network, left, right, node.axes):
            raise ValueError("invalid plan cost receipt")

    if plan.mask != network.full:
        raise ValueError("plan does not cover all operands")
    inspect(plan)
