"""Check both numeric output and resource claims against independent accounts."""

from math import isclose

from .ledger import replay
from .reference import evaluate


def verify(network, executable, result, *, abs_tol=1e-11, rel_tol=1e-11):
    direct = evaluate(network)
    peak, remaining = replay(result.journal)
    held = executable.tree.held
    return (
        peak == result.temporary_peak == executable.tree.peak
        and remaining == ({network.full: held} if held else {})
        and result.input_slots == sum(len(t.values) for t in network.inputs)
        and result.work == executable.tree.work
        and direct.axes == result.tensor.axes
        and direct.shape == result.tensor.shape
        and all(
            isclose(a, b, abs_tol=abs_tol, rel_tol=rel_tol)
            for a, b in zip(direct.values, result.tensor.values)
        )
    )
