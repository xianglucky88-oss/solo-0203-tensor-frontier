"""Labeled dense tensor networks with exact binary-plan frontier search."""

from .evaluate import sum_product
from .execute import run
from .network import compile
from .runtime import bind
from .tensor import Tensor

__all__ = ["Tensor", "compile", "bind", "run", "sum_product"]


def load_two_stage_order(path):
    """Load and validate a two-stage batched-inference work order."""
    from .workorder import load_order

    return load_order(path)


def legal_plans(order, budgets):
    """Return every permitted placement with its pre-execution projection."""
    from .placement import legal_projections

    return legal_projections(order, budgets)


def run_two_stage(order, placement, budgets, batches):
    """Execute both stages over the given micro-batches for one placement."""
    from .pipeline import execute_batches

    return execute_batches(order, placement, budgets, batches)


def certify_two_stage(order, placement_id, receipts, budgets):
    """Adjudicate a placement from the valid receipts received so far."""
    from .certify import certify_placement

    return certify_placement(order, placement_id, receipts, budgets)
