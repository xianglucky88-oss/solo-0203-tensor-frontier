"""Acceptance batches for the segmented two-end contract.

Every batch is a work order whose budgets have already been confirmed feasible
by the order geometry.  Each required batch is exercised under two legal
partitions of the *same* batch and, within each partition, both receipt
arrival orders.  Acceptance needs, for every run: the complete delivery, the
numeric check against a centralized exact contraction, and the two-end peak
check.

The required batches cover

* positive/negative segment cancellation, where one segment's exact partial
  sum reaches ``2e308`` -- outside the ordinary float range -- and the batch
  reading cancels back to a true zero;
* individual products that are representable while one end's exact partial
  sum leaves the ordinary range, with a representable batch reading.
"""

from dataclasses import dataclass

from .acceptance import verify_batch
from .accounting import order_accounts
from .endpoint import run_endpoint
from .order import End, Order, Sample, Segment, Source
from .receiver import deliver
from .tensor import Tensor


def _sources(spec):
    return tuple(
        Source(name, version, tensor.axes, tensor.shape)
        for name, version, tensor in spec
    )


@dataclass(frozen=True)
class Case:
    name: str
    tensors: dict
    orders: tuple  # two legal partitions of one batch

    def payload(self, order, end_name):
        end = order.end(end_name)
        return {grant.name: self.tensors[grant.name] for grant in end.grants}


def cancellation_case():
    """Two box segments whose exact partials are +2e308 and -2e308."""
    big = 1e308
    A = Tensor(("k1", "k2"), (2, 2), (big, big, -big, -big))
    u = Tensor(("k1",), (2,), (1.0, 1.0))
    v = Tensor(("k2",), (2,), (1.0, 1.0))
    spec = (("A", "base", A), ("u", "base", u), ("v", "base", v))
    sources = _sources(spec)
    tensors = {"A": A, "u": u, "v": v}

    by_k1 = Sample(
        "cancel",
        (),
        sources,
        "box",
        (
            Segment("lo", (("k1", (0,)), ("k2", (0, 1))), ("A", "u", "v")),
            Segment("hi", (("k1", (1,)), ("k2", (0, 1))), ("A", "u", "v")),
        ),
    )
    order_k1 = Order(
        "cancel-k1",
        (by_k1,),
        (End("west", ("lo",), sources, 10**6), End("east", ("hi",), sources, 10**6)),
    )

    by_k2 = Sample(
        "cancel",
        (),
        sources,
        "box",
        (
            Segment("lo", (("k1", (0, 1)), ("k2", (0,))), ("A", "u", "v")),
            Segment("hi", (("k1", (0, 1)), ("k2", (1,))), ("A", "u", "v")),
        ),
    )
    order_k2 = Order(
        "cancel-k2",
        (by_k2,),
        (End("west", ("lo",), sources, 10**6), End("east", ("hi",), sources, 10**6)),
    )
    return Case("cancellation", tensors, (order_k1, order_k2))


def out_of_range_case():
    """Each product is representable; one end's exact partial sum exceeds float.

    Along ``k1`` the first segment's partial is ``2e308`` (overflowing binary64)
    while the batch reading is the representable ``5e307``.
    """
    big = 1e308
    A = Tensor(("k1", "k2"), (2, 2), (big, big, -7.5e307, -7.5e307))
    u = Tensor(("k1",), (2,), (1.0, 1.0))
    v = Tensor(("k2",), (2,), (1.0, 1.0))
    spec = (("A", "base", A), ("u", "base", u), ("v", "base", v))
    sources = _sources(spec)
    tensors = {"A": A, "u": u, "v": v}

    by_k1 = Sample(
        "overflow",
        (),
        sources,
        "box",
        (
            Segment("lo", (("k1", (0,)), ("k2", (0, 1))), ("A", "u", "v")),
            Segment("hi", (("k1", (1,)), ("k2", (0, 1))), ("A", "u", "v")),
        ),
    )
    order_k1 = Order(
        "overflow-k1",
        (by_k1,),
        (End("west", ("lo",), sources, 10**6), End("east", ("hi",), sources, 10**6)),
    )

    by_k2 = Sample(
        "overflow",
        (),
        sources,
        "box",
        (
            Segment("lo", (("k1", (0, 1)), ("k2", (0,))), ("A", "u", "v")),
            Segment("hi", (("k1", (0, 1)), ("k2", (1,))), ("A", "u", "v")),
        ),
    )
    order_k2 = Order(
        "overflow-k2",
        (by_k2,),
        (End("west", ("lo",), sources, 10**6), End("east", ("hi",), sources, 10**6)),
    )
    return Case("out-of-range", tensors, (order_k1, order_k2))


def cases():
    return (cancellation_case(), out_of_range_case())


def _receipts_for(case, order, arrival):
    runs = [run_endpoint(order, end.name, case.payload(order, end.name)) for end in order.ends]
    batches = {run.end: run.receipts for run in runs}
    sequence = [end.name for end in order.ends]
    if arrival == "east-first":
        sequence.reverse()
    return tuple(receipt for name in sequence for receipt in batches[name])


def confirmed_feasible(order):
    """Every end's geometric peak fits the budget it was granted."""
    return all(account.fits for account in order_accounts(order).values())


def _resources_ok(order, delivery):
    if not confirmed_feasible(order):
        return False
    geometry = order_accounts(order)
    for end in order.ends:
        row = delivery.accounts[end.name]
        if row["peak"] != geometry[end.name].peak or row["peak"] > end.budget:
            return False
    return True


def run_case(case):
    results = []
    for order in case.orders:
        if not confirmed_feasible(order):
            raise AssertionError(f"batch {order.batch} is not confirmed feasible")
        for arrival in ("west-first", "east-first"):
            delivery = deliver(order, _receipts_for(case, order, arrival))
            payloads = {sample.id: case.tensors for sample in order.samples}
            numeric = all(verdict.ok for verdict in verify_batch(order, payloads, delivery))
            results.append(
                (order.batch, arrival, delivery.ok, numeric, _resources_ok(order, delivery), delivery)
            )
    return tuple(results)


def main():
    failures = []
    for case in cases():
        for batch, arrival, ok, numeric, resources, delivery in run_case(case):
            if ok and numeric and resources:
                print(f"{case.name} {batch} {arrival} PASS")
            else:
                failures.append((case.name, batch, arrival, delivery))
    if failures:
        for name, batch, arrival, delivery in failures:
            print(f"{name} {batch} {arrival} FAIL")
            for issue in delivery.issues:
                print(f"  {issue}")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
