"""Validate a multiway hyperedge, budget accounting and checked plan reuse."""

import sys
from dataclasses import replace

from .assembly import (
    COMPLETE,
    CONFLICT,
    DUPLICATE,
    MISSING,
    STALE,
    Assembler,
)
from .audit import verify
from .boundary import axes_for
from .capacity import ByteCapacityError, replay_byte_journal
from .counting import AssemblyError, assemble_and_submit, prepare, run_counting, submit
from .evaluate import sum_product
from .execute import run
from .factors import Factor
from .incidents import incidence
from .ledger import replay
from .network import compile
from .planner import optimize
from .reference import evaluate
from .reference_counts import (
    brute_force,
    chain_funnel_recurrence,
    memoized_counts,
)
from .reorder import permute
from .runtime import Executable, bind
from .schedule import operations
from .select import CapacityError, choose
from .shards import layout_full, layout_split
from .tensor import Tensor
from .witnesses import review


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
    else:
        raise ValueError(flow)
    print(
        f"{flow} PASS (temporary peak {result.temporary_peak} slots, work {result.work})"
    )


def boolean_factors():
    return (
        Factor("F", ("a", "b"), (2, 2), ((0, 0), (0, 1), (1, 1))),
        Factor("G", ("b", "c"), (2, 2), ((0, 0), (1, 1))),
        Factor("H", ("c",), (2,), ((0,), (1,))),
    )


def funnel_factors(width):
    factors = [
        Factor("F0", ("x", "z"), (2, 2), ((0, 0), (0, 1), (1, 0))),
        Factor(
            "F1", ("z", "y1"), (2, width),
            tuple((0, value) for value in range(width)) + ((1, 0),),
        ),
    ]
    for k in range(2, 8):
        factors.append(
            Factor(
                f"F{k}", (f"y{k - 1}", f"y{k}"), (width, width),
                ((0, 0),)
                + tuple((v, u) for v in range(1, width) for u in range(width)),
            )
        )
    return tuple(factors)


def boolean_main(flow):
    if flow == "exact_counts":
        factors = boolean_factors()
        delivery, _, _ = submit(
            "demo-small", "v1", factors, ("a",), slot_budget=8, byte_budget=10 ** 9
        )
        sizes = {"a": 2, "b": 2, "c": 2}
        brute, _ = brute_force(factors, sizes, ("a",))
        memo, _ = memoized_counts(factors, sizes, ("a",))
        expected = tuple(brute[coordinate] for coordinate in brute)
        assert delivery.counts == expected == tuple(memo[coordinate] for coordinate in memo)
        assert all(isinstance(value, int) for value in delivery.counts)
        assert all(
            (count > 0) == (witness is not None)
            for count, witness in zip(delivery.counts, delivery.witnesses)
        )
        for coordinate, count, witness in zip(
            ((0,), (1,)), delivery.counts, delivery.witnesses
        ):
            if count:
                assert review(witness, factors, "demo-small", "v1", ("a",), coordinate)
        print(
            f"{flow} PASS (counts {delivery.counts}, peak {delivery.peak_bytes} bytes,"
            f" {delivery.temporary_peak_slots} temporary slots)"
        )
        return

    if flow == "indistinguishable_float":
        width = 256
        factors = funnel_factors(width)
        sizes = {"x": 2, "z": 2, **{f"y{i}": width for i in range(1, 8)}}
        delivery, _, _ = submit(
            "demo-funnel", "v1", factors, ("x",), slot_budget=10 ** 6, byte_budget=10 ** 9
        )
        # Independent oracles: a linear-chain recurrence on the real funnel and
        # brute force on the same topology scaled down to an enumerable size.
        recurrence = chain_funnel_recurrence(factors, sizes, ("x",), "z")
        assert delivery.counts == tuple(
            recurrence[coordinate] for coordinate in sorted(recurrence)
        )
        small_factors = funnel_factors(4)
        small_sizes = {"x": 2, "z": 2, **{f"y{i}": 4 for i in range(1, 8)}}
        brute, _ = brute_force(small_factors, small_sizes, ("x",))
        small_recurrence = chain_funnel_recurrence(
            small_factors, small_sizes, ("x",), "z"
        )
        assert {key: brute[key] for key in sorted(brute)} == small_recurrence
        hand = width
        for _ in range(6):
            hand = 1 + (width - 1) * hand
        assert delivery.counts == (hand + 1, hand)
        assert delivery.counts[0] - delivery.counts[1] == 1
        assert all(value > 2 ** 53 for value in delivery.counts)
        assert float(delivery.counts[0]) == float(delivery.counts[1])
        assert all(
            review(witness, factors, "demo-funnel", "v1", ("x",), coordinate)
            for coordinate, count, witness in zip(
                ((0,), (1,)), delivery.counts, delivery.witnesses
            )
            if count
        )
        print(
            f"{flow} PASS (counts {delivery.counts}, float readings"
            f" {tuple(map(float, delivery.counts))}, peak {delivery.peak_bytes} bytes)"
        )
        return

    if flow == "shards":
        geometry = (
            Factor(
                "P", ("i", "j"), (4, 2),
                tuple(
                    (i, j) for i in range(4) for j in range(2)
                    if i != j % 4 or j == 0
                ),
            ),
            Factor(
                "Q", ("j", "k"), (2, 3),
                tuple((j, k) for j in range(2) for k in range(3)),
            ),
        )
        full = [shard for factor in geometry for shard in layout_full(factor, "v3")]
        split = [
            shard for factor in geometry
            for shard in layout_split(factor, "v3", factor.shape[0])
        ]
        d_full, receipts_full, _, _ = assemble_and_submit(
            "demo-shard", "v3", geometry, full, ("i", "k"), 64, 10 ** 9
        )
        d_split, receipts_split, _, _ = assemble_and_submit(
            "demo-shard", "v3", geometry, list(reversed(split)), ("i", "k"), 64, 10 ** 9
        )
        sizes = {"i": 4, "j": 2, "k": 3}
        brute, _ = brute_force(geometry, sizes, ("i", "k"))
        expected = tuple(brute[coordinate] for coordinate in brute)
        assert d_full.counts == d_split.counts == expected
        assert all(receipt.status == COMPLETE for receipt in receipts_full + receipts_split)
        assembler = Assembler(geometry, "v3")
        duplicate = assembler.ingest(split[0])
        assert assembler.ingest(split[0]).status == DUPLICATE
        for shard in split[1:]:
            assembler.ingest(shard)
        assert all(receipt.status == COMPLETE for receipt in assembler.receipts())
        assert duplicate.pieces_seen == 1
        stale = Assembler(geometry, "v3")
        assert stale.ingest(replace(split[0], version="v2")).status == STALE
        missing = Assembler(geometry, "v3")
        missing.ingest(split[0])
        assert any(receipt.status == MISSING for receipt in missing.receipts())
        try:
            submit("demo-shard", "v3", geometry, ("i", "k"), 64, 10 ** 9, assembler=missing)
        except AssemblyError as exc:
            assert exc.missing
        else:
            raise AssertionError("incomplete shard set accepted")
        conflict = Assembler(geometry, "v3")
        conflict.ingest(split[0])
        assert conflict.ingest(replace(split[0], tuples=())).status == CONFLICT
        print(
            f"{flow} PASS (counts {d_full.counts}, stale/missing/conflict/duplicate all"
            " classified)"
        )
        return

    if flow == "witness_review":
        factors = boolean_factors()
        delivery, _, _ = submit(
            "demo-review", "v1", factors, ("a",), slot_budget=8, byte_budget=10 ** 9
        )
        witness = next(item for item in delivery.witnesses if item is not None)
        coordinate = tuple(value for _, value in witness.coordinate)
        assert review(witness, factors, "demo-review", "v1", ("a",), coordinate)
        assert not review(witness, factors, "other-request", "v1", ("a",), coordinate)
        assert not review(witness, factors, "demo-review", "v9", ("a",), coordinate)
        assert not review(
            witness, factors, "demo-review", "v1", ("a",), (1 - coordinate[0],)
        )
        tampered = replace(
            witness,
            token=witness.token[:-1] + ("0" if witness.token[-1] != "0" else "1"),
        )
        assert not review(tampered, factors, "demo-review", "v1", ("a",), coordinate)
        network, _ = prepare(factors, ("a",), 8)
        plans = optimize(network)
        for plan in plans:
            executable = Executable(
                network.binding, plan, max(item.peak for item in plans)
            )
            planned, _, _ = run_counting(
                "demo-review", "v1", network, executable, factors, 10 ** 9
            )
            assert planned.counts == delivery.counts
            for point, count, item in zip(
                ((0,), (1,)), planned.counts, planned.witnesses
            ):
                if count:
                    assert review(item, factors, "demo-review", "v1", ("a",), point)
        print(f"{flow} PASS (cross request/version/coordinate/token all rejected)")
        return

    if flow == "byte_budget":
        geometry = (
            Factor(
                "P", ("i", "j"), (4, 2),
                tuple(
                    (i, j) for i in range(4) for j in range(2)
                    if i != j % 4 or j == 0
                ),
            ),
            Factor(
                "Q", ("j", "k"), (2, 3),
                tuple((j, k) for j in range(2) for k in range(3)),
            ),
        )
        shards = [shard for factor in geometry for shard in layout_full(factor, "v3")]
        delivery, _, _, journal = assemble_and_submit(
            "demo-bytes", "v3", geometry, shards, ("i", "k"), 64, 10 ** 9
        )
        peak, held = replay_byte_journal(journal)
        assert not held and peak >= delivery.peak_bytes
        try:
            replay_byte_journal(journal + (("release", "ghost", 1, 0),))
        except ValueError:
            pass
        else:
            raise AssertionError("malformed byte journal accepted")
        # Probe for the minimum feasible budget, then prove one byte less fails.
        low, high = 1, 10 ** 9
        while low < high:
            middle = (low + high) // 2
            try:
                assemble_and_submit(
                    "demo-bytes", "v3", geometry, shards, ("i", "k"), 64, middle
                )
            except ByteCapacityError:
                low = middle + 1
            else:
                high = middle
        minimum = low
        try:
            assemble_and_submit(
                "demo-bytes", "v3", geometry, shards, ("i", "k"), 64, minimum - 1
            )
        except ByteCapacityError as exc:
            assert exc.requested > exc.available
        else:
            raise AssertionError("byte overrun accepted")
        try:
            submit("demo-bytes", "v3", boolean_factors(), ("a",), 0, 10 ** 9)
        except CapacityError as exc:
            assert exc.required > 0
        else:
            raise AssertionError("temporary slot budget ignored")
        print(
            f"{flow} PASS (peak {delivery.peak_bytes} resident bytes, slot limit"
            " retained)"
        )
        return

    raise ValueError(flow)


BOOLEAN_FLOWS = (
    "exact_counts",
    "indistinguishable_float",
    "shards",
    "witness_review",
    "byte_budget",
)


if __name__ == "__main__":
    flow = sys.argv[1]
    if flow in BOOLEAN_FLOWS:
        boolean_main(flow)
    else:
        main(flow)
