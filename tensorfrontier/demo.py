"""Validate a multiway hyperedge, budget accounting and checked plan reuse."""

import sys
from dataclasses import replace

from .audit import verify
from .boundary import axes_for
from .evaluate import sum_product
from .execute import run
from .incidents import incidence
from .ledger import replay
from .network import compile
from .planner import optimize
from .reference import evaluate
from .reorder import permute
from .runtime import bind
from .schedule import operations
from .select import CapacityError, choose
from .tensor import Tensor


def example():
    return (
        Tensor(("a", "k"), (2, 3), (1, 0, 2, 4, 1, -1)),
        Tensor(("k", "b"), (3, 2), (1, 2, 3, 4, 5, 6)),
        Tensor(("k", "p"), (3, 2), (0, 1, 1, 0, 0, 2)),
        Tensor(("p",), (2,), (2, -1)),
    )


def main(flow):
    operands = example()
    network = compile(operands, ("b", "a"))
    executable = bind(network, 100)
    result = run(network, executable)
    if flow == "compile":
        assert "k" in axes_for(network)[3] and "k" not in network.output
    elif flow == "plan":
        points = optimize(network)
        try:
            choose(network, 0)
        except CapacityError as exc:
            assert exc.required == min(p.peak for p in points) > 0
        else:
            raise AssertionError("zero budget accepted")
    elif flow == "execute":
        assert verify(network, executable, result) and result.temporary_peak <= 100
    elif flow == "output":
        other = sum_product(operands, ("a", "b"), 100)
        assert permute(other.tensor, ("b", "a")) == result.tensor
        scalar = sum_product((operands[0],), (), 1)
        assert scalar.tensor.values == (7.0,)
    elif flow == "replay":
        same_shapes = compile(
            (*operands[:-1], Tensor(("p",), (2,), (5, 1))), network.output
        )
        assert run(same_shapes, executable).tensor == evaluate(same_shapes)
        try:
            run(network, replace(executable, tree=replace(executable.tree, peak=0)))
        except ValueError:
            pass
        else:
            raise AssertionError("forged peak accepted")
    elif flow == "audit":
        direct = evaluate(network)
        assert direct.values == result.tensor.values and verify(
            network, executable, result
        )
    elif flow == "lifetime":
        peak, live = replay(result.journal)
        assert peak == result.temporary_peak
        assert live == {network.full: len(result.tensor.values)}
        bad = (*result.journal, ("release", network.full, 4, 1))
        try:
            replay(bad)
        except ValueError:
            pass
        else:
            raise AssertionError("inconsistent final live count accepted")
    elif flow == "hyperedge":
        masks = incidence(network)
        assert masks["k"].bit_count() == 3
        for node in operations(executable.tree):
            if node.mask & masks["k"] and masks["k"] & ~node.mask:
                assert "k" in node.axes
        assert verify(network, executable, result)
    elif flow == "axis_validation":
        wrong = Tensor(("k",), (2,), (1, 1))
        for inputs, axes in (((operands[0], wrong), ("a",)), (operands, ("unknown",))):
            try:
                compile(inputs, axes)
            except ValueError:
                pass
            else:
                raise AssertionError("invalid shape or output accepted")
    elif flow == "pass_through":
        source = compile((operands[0],), operands[0].axes)
        same = run(source, bind(source, 0))
        assert (
            same.tensor is operands[0] and same.temporary_peak == 0 and not same.journal
        )
        transpose = compile((operands[0],), ("k", "a"))
        assert run(transpose, bind(transpose, 6)).tensor == permute(
            operands[0], ("k", "a")
        )
    elif flow == "correction":
        from .correction_scenario import run_demo

        run_demo(verbose=True)
        return
    else:
        raise ValueError(flow)
    print(
        f"{flow} PASS (temporary peak {result.temporary_peak} slots, work {result.work})"
    )


if __name__ == "__main__":
    main(sys.argv[1])
