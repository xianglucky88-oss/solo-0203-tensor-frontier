"""Exploratory checks for the exact integer boolean inference subsystem."""

import dataclasses as dc
import random
import sys

sys.path.insert(0, "/workspace")

from tensorfrontier.assembly import (
    STALE,
    CONFLICT,
    MISSING,
    DUPLICATE,
    COMPLETE,
    Assembler,
)
from tensorfrontier.capacity import ByteCapacityError, ByteMeter
from tensorfrontier.counting import AssemblyError, assemble_and_submit, prepare, run_counting, submit
from tensorfrontier.factors import Factor
from tensorfrontier.planner import optimize
from tensorfrontier.reference_counts import (
    brute_force,
    chain_funnel_recurrence,
    memoized_counts,
)
from tensorfrontier.runtime import Executable
from tensorfrontier.select import CapacityError as SlotCapacityError
from tensorfrontier.shards import layout_full, layout_split
from tensorfrontier.witnesses import review

failures = []


def check(condition, label):
    print(("ok   " if condition else "FAIL ") + label)
    if not condition:
        failures.append(label)


# ---------------------------------------------------------------- small request
F = Factor("F", ("a", "b"), (2, 2), ((0, 0), (0, 1), (1, 1)))
G = Factor("G", ("b", "c"), (2, 2), ((0, 0), (1, 1)))
H = Factor("H", ("c",), (2,), ((0,), (1,)))
factors = (F, G, H)
sizes = {"a": 2, "b": 2, "c": 2}
delivery, slot_journal, byte_journal = submit(
    "req-small", "v7", factors, ("a",), slot_budget=8, byte_budget=10 ** 9
)
bf, _ = brute_force(factors, sizes, ("a",))
mm, _ = memoized_counts(factors, sizes, ("a",))
ref = tuple(bf[k] for k in bf)
check(delivery.counts == ref == tuple(mm[k] for k in mm), "small counts match both oracles")
check(all(isinstance(c, int) for c in delivery.counts), "counts are exact ints")
check(
    all((c > 0) == (w is not None) for c, w in zip(delivery.counts, delivery.witnesses)),
    "positive coords have witnesses, zero coords none",
)
check(
    all(
        review(w, factors, "req-small", "v7", ("a",), coord)
        for coord, c, w in zip(((0,), (1,)), delivery.counts, delivery.witnesses)
        if c
    ),
    "every witness re-reviews against same-version factors",
)
check(delivery.factor_versions == (("F", "v7"), ("G", "v7"), ("H", "v7")), "version ledger")
check(delivery.coverage == (("F", 4, 3), ("G", 4, 2), ("H", 2, 2)), "coverage ledger")

# witness cannot be moved to another request / version / coordinate, or forged
w0 = next(w for w in delivery.witnesses if w is not None)
w0_coord = tuple(v for _, v in w0.coordinate)
other_coord = (1 - w0_coord[0],)
check(not review(w0, factors, "req-other", "v7", ("a",), w0_coord), "reject other request")
check(not review(w0, factors, "req-small", "v8", ("a",), w0_coord), "reject other version")
check(not review(w0, factors, "req-small", "v7", ("a",), other_coord), "reject other coordinate")
forged_token = dc.replace(w0, token=w0.token[:-1] + ("0" if w0.token[-1] != "0" else "1"))
check(not review(forged_token, factors, "req-small", "v7", ("a",), w0_coord), "reject forged token")
forged_assignment = dc.replace(w0, assignment=(("a", 1),) + w0.assignment[1:])
check(not review(forged_assignment, factors, "req-small", "v7", ("a",), (1,)), "reject forged assignment")
# witness from a different request's delivery cannot be replayed here
other_delivery, _, _ = submit(
    "req-other", "v7", factors, ("a",), slot_budget=8, byte_budget=10 ** 9
)
other_w = next(w for w in other_delivery.witnesses if w is not None)
check(not review(other_w, factors, "req-small", "v7", ("a",), w0_coord), "cross-request witness rejected")

# ----------------------------------------------- unary reduction and passthrough
single = Factor(
    "S", ("x", "y"), (2, 3),
    tuple((i, j) for i in range(2) for j in range(3) if (i + j) % 2 == 0),
)
net, exe = prepare((single,), ("x",), slot_budget=6)
d1, _, _ = run_counting("u", "v1", net, exe, (single,), 10 ** 9)
bf1, _ = brute_force((single,), {"x": 2, "y": 3}, ("x",))
check(d1.counts == tuple(bf1[k] for k in bf1), "unary reduction exact")
net2, exe2 = prepare((single,), ("x", "y"), slot_budget=0)
d2, _, _ = run_counting("u", "v1", net2, exe2, (single,), 10 ** 9)
check(
    d2.counts == tuple(1 if (i + j) % 2 == 0 else 0 for i in range(2) for j in range(3)),
    "unary passthrough keeps the factor indicator",
)

# ----------------- funnel: adjacent output counts differ by one above 2^53
D = 256
funnel = [
    Factor("F0", ("x", "z"), (2, 2), ((0, 0), (0, 1), (1, 0))),
    Factor(
        "F1", ("z", "y1"), (2, D),
        tuple((0, v) for v in range(D)) + ((1, 0),),
    ),
]
for k in range(2, 8):
    funnel.append(
        Factor(
            f"F{k}", (f"y{k - 1}", f"y{k}"), (D, D),
            ((0, 0),) + tuple((v, u) for v in range(1, D) for u in range(D)),
        )
    )
funnel = tuple(funnel)
funnel_sizes = {"x": 2, "z": 2, **{f"y{i}": D for i in range(1, 8)}}
big, _, _ = submit("big", "v1", funnel, ("x",), slot_budget=10 ** 6, byte_budget=10 ** 9)
rec_big = chain_funnel_recurrence(funnel, funnel_sizes, ("x",), "z")
ref_big = tuple(rec_big[k] for k in sorted(rec_big))
check(big.counts == ref_big, "funnel counts match independent chain recurrence")
# the recurrence oracle itself agrees with brute force on a scaled-down funnel
small_funnel = []
for factor in funnel:
    if factor.name == "F0":
        small_funnel.append(factor)
    elif factor.name == "F1":
        small_funnel.append(Factor("F1", ("z", "y1"), (2, 4),
                                   tuple((0, v) for v in range(4)) + ((1, 0),)))
    else:
        small_funnel.append(
            Factor(factor.name, factor.axes, (4, 4),
                   ((0, 0),) + tuple((v, u) for v in range(1, 4) for u in range(4)))
        )
small_sizes = {"x": 2, "z": 2, **{f"y{i}": 4 for i in range(1, 8)}}
bf_small, _ = brute_force(tuple(small_funnel), small_sizes, ("x",))
rec_small = chain_funnel_recurrence(tuple(small_funnel), small_sizes, ("x",), "z")
check(
    {key: bf_small[key] for key in sorted(bf_small)} == rec_small,
    "funnel recurrence agrees with brute force at enumerable scale",
)
# algebraic third reference: A_0 = D, A_l = 1 + (D-1) A_{l-1}; K = A_6
A = D
for _ in range(6):
    A = 1 + (D - 1) * A
check(big.counts == (A + 1, A), "funnel counts match hand recurrence")
check(big.counts[0] - big.counts[1] == 1, "the two counts differ by exactly one")
check(all(c > 2 ** 53 for c in big.counts), "counts exceed the float64 exact-integer range")
check(float(big.counts[0]) == float(big.counts[1]), "the one-unit difference is invisible to float")
check(
    all(
        review(w, funnel, "big", "v1", ("x",), coord)
        for coord, c, w in zip(((0,), (1,)), big.counts, big.witnesses)
        if c
    ),
    "funnel witnesses valid",
)

# ----------------------------- all frontier plans agree coordinate-wise
network_small, _ = prepare(factors, ("a",), 10 ** 6)
manual_plans = optimize(network_small)
peak_needed = max(p.peak for p in manual_plans)
results = []
for plan in manual_plans:
    exe = Executable(network_small.binding, plan, peak_needed)
    d, _, _ = run_counting("req-small", "v7", network_small, exe, factors, 10 ** 9)
    results.append(d.counts)
    for coord, c, w in zip(((0,), (1,)), d.counts, d.witnesses):
        if c:
            check(review(w, factors, "req-small", "v7", ("a",), coord), "plan witness valid")
check(all(r == results[0] for r in results), "all frontier plans agree coordinate-wise")

# ------------------------------------------------------------ shard assembly
geom = (
    Factor(
        "P", ("i", "j"), (4, 2),
        tuple((i, j) for i in range(4) for j in range(2) if i != j % 4 or j == 0),
    ),
    Factor("Q", ("j", "k"), (2, 3), tuple((j, k) for j in range(2) for k in range(3))),
)
full_shards = [s for f in geom for s in layout_full(f, "v3")]
split_shards = [s for f in geom for s in layout_split(f, "v3", f.shape[0])]
rng = random.Random(42)
rng.shuffle(full_shards)
rng.shuffle(split_shards)
d_full, receipts_full, _, journal_full = assemble_and_submit(
    "shard-req", "v3", geom, full_shards, ("i", "k"), 64, 10 ** 9
)
d_split, receipts_split, _, journal_split = assemble_and_submit(
    "shard-req", "v3", geom, split_shards, ("i", "k"), 64, 10 ** 9
)
# different arrival order of the same split layout
d_split_rev, _, _, _ = assemble_and_submit(
    "shard-req", "v3", geom, list(reversed(split_shards)), ("i", "k"), 64, 10 ** 9
)
check(d_full.counts == d_split.counts == d_split_rev.counts, "layouts and arrival orders agree")
bf_s, _ = brute_force(geom, {"i": 4, "j": 2, "k": 3}, ("i", "k"))
check(d_full.counts == tuple(bf_s[k] for k in bf_s), "assembled counts match brute force")
check(all(r.status == COMPLETE for r in receipts_full + receipts_split), "receipts complete")
out_sizes = {"i": 4, "k": 3}
check(
    all(
        review(w, geom, "shard-req", "v3", ("i", "k"), coord)
        for coord, c, w in zip(d_full.coordinates(out_sizes), d_full.counts, d_full.witnesses)
        if c
    )
    and all(
        review(w, geom, "shard-req", "v3", ("i", "k"), coord)
        for coord, c, w in zip(d_split.coordinates(out_sizes), d_split.counts, d_split.witnesses)
        if c
    ),
    "both layouts produce valid witnesses",
)

# duplicate identical resend counted once
asm = Assembler(geom, "v3")
one = split_shards[0]
asm.ingest(one)
r2 = asm.ingest(one)
check(r2.status == DUPLICATE and r2.duplicates == 1, "identical resend is a duplicate event")
# completing via assembler still works despite the resend
for shard in split_shards[1:]:
    asm.ingest(shard)
check(all(r.status == COMPLETE for r in asm.receipts()), "duplicate resend still completes once")

# stale version reported
stale = dc.replace(one, version="v2")
check(Assembler(geom, "v3").ingest(stale).status == STALE, "older version reported stale")

# same-version missing piece
asm3 = Assembler(geom, "v3")
asm3.ingest(split_shards[0])
statuses = {r.factor: r.status for r in asm3.receipts()}
check(statuses[split_shards[0].factor] == MISSING, "same version missing pieces reported")
try:
    submit("x", "v3", geom, ("i", "k"), 64, 10 ** 9, assembler=asm3)
except AssemblyError as exc:
    check(bool(exc.missing), "missing-piece assembly refuses delivery")
else:
    check(False, "missing-piece assembly refuses delivery")

# same-version conflict: resend same piece with different payload
asm4 = Assembler(geom, "v3")
asm4.ingest(one)
check(asm4.ingest(dc.replace(one, tuples=())).status == CONFLICT, "same-version piece conflict reported")
check(Assembler(geom, "v3").ingest(dc.replace(one, shape=(5, 2))).status == CONFLICT, "geometry mismatch conflict")

# ------------------------------------------------------------- byte capacity
peak = d_full.peak_bytes
check(peak > 0, "peak bytes measured")
# minimum feasible budget found by probing; one byte less must fail
lo, hi = 1, 10 ** 9
while lo < hi:
    mid = (lo + hi) // 2
    try:
        assemble_and_submit("shard-req", "v3", geom, full_shards, ("i", "k"), 64, mid)
    except ByteCapacityError:
        lo = mid + 1
    else:
        hi = mid
minimum = lo
try:
    assemble_and_submit("shard-req", "v3", geom, full_shards, ("i", "k"), 64, minimum - 1)
except ByteCapacityError:
    check(True, "one byte under the minimum budget rejected")
else:
    check(False, "one byte under the minimum budget rejected")
# a generous budget covers the verification and delivery staging on top of the root tables
roomy = peak * 4
d_ok, _, _, byte_journal_ok = assemble_and_submit(
    "shard-req", "v3", geom, full_shards, ("i", "k"), 64, roomy
)
from tensorfrontier.capacity import ByteMeter, replay_byte_journal
replayed_peak, held = replay_byte_journal(byte_journal_ok)
check(not held, "byte journal drains to no live reservations")
check(replayed_peak >= d_ok.peak_bytes, "replayed peak covers the working set")
check(d_ok.peak_bytes <= roomy, "delivery peak within the granted budget")
# malformed byte journals are rejected like the slot ledger
from tensorfrontier.capacity import replay_byte_journal as replay2
bad_journal = byte_journal_ok + (("release", "ghost", 1, 0),)
try:
    replay2(bad_journal)
except ValueError:
    check(True, "malformed byte journal rejected")
else:
    check(False, "malformed byte journal rejected")

# ---------------------------------------------------------------- slot budget
try:
    submit("z", "v1", factors, ("a",), slot_budget=0, byte_budget=10 ** 9)
except SlotCapacityError as exc:
    check(exc.required > 0, "original temporary slot limit still enforced")
else:
    check(False, "slot budget enforced")

# forged plan binding still rejected by the shared validator
bad_exe = Executable(network_small.binding, dc.replace(manual_plans[0], peak=0), 0)
try:
    run_counting("req-small", "v7", network_small, bad_exe, factors, 10 ** 9)
except ValueError:
    check(True, "forged plan rejected")
else:
    check(False, "forged plan rejected")

print()
if failures:
    print(f"{len(failures)} FAILURES")
    sys.exit(1)
print("ALL CHECKS PASSED")
