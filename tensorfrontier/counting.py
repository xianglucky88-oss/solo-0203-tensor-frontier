"""Run exact integer boolean inference on the plans already bound to a request."""

from .assembly import Assembler
from .capacity import ByteMeter
from .delivery import Delivery
from .itensor import ITensor, contract
from .metering import Meter
from .network import compile
from .offset import position
from .runtime import bind, validate
from .schedule import operations
from .witnesses import leaf as leaf_witness
from .witnesses import merge as merge_witness
from .witnesses import review
from .witnesses import seal as seal_witness


class AssemblyError(ValueError):
    def __init__(self, receipts, missing, conflicts):
        self.receipts = tuple(receipts)
        self.missing = tuple(missing)
        self.conflicts = tuple(conflicts)
        super().__init__(
            f"factor assembly incomplete (missing {self.missing}, conflicts {self.conflicts})"
        )


def prepare(factors, output, slot_budget):
    """Compile the factor geometry and bind the binary plan under the slot limit."""
    factors = tuple(factors)
    names = [factor.name for factor in factors]
    if len(set(names)) != len(names):
        raise ValueError("factor names must be unique within a request")
    network = compile(factors, tuple(output))
    return network, bind(network, slot_budget)


def _leaf_point(factor, flat_index):
    point = []
    for size in reversed(factor.shape):
        point.append(flat_index % size)
        flat_index //= size
    return tuple(reversed(point))


def _coordinate_tuples(shape):
    if not shape:
        yield ()
        return
    head, *rest = shape
    for value in range(head):
        for tail in _coordinate_tuples(tuple(rest)):
            yield (value, *tail)


def _hidden_assignments(sizes, hidden):
    def recurse(index, current):
        if index == len(hidden):
            yield tuple(current)
            return
        axis = hidden[index]
        for value in range(sizes[axis]):
            current.append(value)
            yield from recurse(index + 1, current)
            current.pop()
    yield from recurse(0, [])


def _held_plans(plan):
    return {node.mask: node.held for node in operations(plan)}


def run_counting(request_id, version, network, executable, factors, byte_budget):
    validate(network, executable)
    factors = tuple(factors)
    plan = executable.tree
    held_slots = _held_plans(plan)
    slot_meter = Meter(executable.slots)
    byte_meter = ByteMeter(byte_budget)

    tables, witness_tables, labels = {}, {}, {}
    for i, factor in enumerate(factors):
        mask = 1 << i
        t_label, w_label = f"leaf:{mask}:tensor", f"leaf:{mask}:witnesses"
        table = ITensor.from_factor(factor)
        byte_meter.claim(t_label, table)
        leaves = [None] * factor.volume
        for flat_index, value in enumerate(table.counts):
            if not value:
                continue
            point = _leaf_point(factor, flat_index)
            leaves[flat_index] = leaf_witness(factor, point)
        byte_meter.claim(w_label, leaves)
        tables[mask] = table
        witness_tables[mask] = leaves
        labels[mask] = (t_label, w_label)

    for step in operations(plan):
        left_mask = step.left.mask
        right_mask = None if step.right is None else step.right.mask
        slot_meter.claim(step.mask, step.held)
        left = tables[left_mask]
        right = None if right_mask is None else tables[right_mask]
        result = contract(network.sizes, step.axes, left, right)
        t_label, w_label = (
            f"node:{step.mask}:tensor",
            f"node:{step.mask}:witnesses",
        )
        byte_meter.claim(t_label, result)
        hidden = tuple(
            sorted((set(left.axes) | (set(right.axes) if right else set())) - set(step.axes))
        )
        result_witnesses = [None] * len(result.counts)
        for flat_index, count in enumerate(result.counts):
            if not count:
                continue
            coordinate = tuple(
                value for value in _at_index(result.shape, flat_index)
            )
            lookup = dict(zip(step.axes, coordinate))
            chosen = None
            for values in _hidden_assignments(network.sizes, hidden):
                lookup.update(zip(hidden, values))
                left_witness = witness_tables[left_mask][position(left, lookup)]
                if left_witness is None:
                    continue
                if right is None:
                    chosen = left_witness
                    break
                right_witness = witness_tables[right_mask][position(right, lookup)]
                if right_witness is None:
                    continue
                chosen = merge_witness(left_witness, right_witness)
                break
            if chosen is None:
                raise RuntimeError("positive count produced without a supporting witness")
            result_witnesses[flat_index] = chosen
        byte_meter.claim(w_label, result_witnesses)
        for child_mask in (left_mask, right_mask):
            if child_mask is None or not held_slots.get(child_mask):
                continue
            del tables[child_mask]
            del witness_tables[child_mask]
            slot_meter.release(child_mask)
            child_t_label, child_w_label = labels.pop(child_mask)
            byte_meter.release(child_t_label)
            byte_meter.release(child_w_label)
        tables[step.mask] = result
        witness_tables[step.mask] = result_witnesses
        labels[step.mask] = (t_label, w_label)

    root_mask = plan.mask
    root = tables[root_mask]
    root_compact = witness_tables[root_mask]
    verified = []
    root_witnesses = []
    for coordinate, count, compact in zip(
        _coordinate_tuples(root.shape), root.counts, root_compact
    ):
        if count == 0:
            if compact is not None:
                raise RuntimeError("zero count must not carry a witness")
            root_witnesses.append(None)
            continue
        witness = seal_witness(request_id, version, root.axes, compact)
        if not review(
            witness, factors, request_id, version, root.axes, coordinate
        ):
            raise RuntimeError("witness failed independent factor-by-factor review")
        verified.append(witness)
        root_witnesses.append(witness)
    working_peak = byte_meter.peak
    byte_meter.claim("witness-verification", tuple(verified))
    factor_versions = tuple((factor.name, version) for factor in factors)
    coverage = tuple(
        (factor.name, factor.volume, len(factor.allowed)) for factor in factors
    )
    delivery = Delivery(
        request_id,
        version,
        root.axes,
        root.shape,
        root.counts,
        tuple(root_witnesses),
        factor_versions,
        coverage,
        slot_meter.peak,
        working_peak,
    )
    byte_meter.claim("delivery", delivery)
    byte_meter.release("delivery")
    byte_meter.release("witness-verification")
    for label in tuple(byte_meter.tickets):
        byte_meter.release(label)
    return delivery, tuple(slot_meter.records), tuple(byte_meter.journal)


def _at_index(shape, flat_index):
    coordinate = []
    for size in reversed(shape):
        coordinate.append(flat_index % size)
        flat_index //= size
    return tuple(reversed(coordinate))


def submit(
    request_id,
    version,
    factors,
    output,
    slot_budget,
    byte_budget,
    assembler=None,
):
    factors = tuple(factors)
    network, executable = prepare(factors, output, slot_budget)
    if assembler is not None:
        assembled, receipts, missing, conflicts = assembler.finalize()
        if assembled is None:
            raise AssemblyError(receipts, missing, conflicts)
        factors = assembled
    return run_counting(
        request_id, version, network, executable, factors, byte_budget
    )


def assemble_and_submit(
    request_id,
    version,
    geometry,
    shards,
    output,
    slot_budget,
    byte_budget,
):
    assembler = Assembler(geometry, version)
    for shard in shards:
        assembler.ingest(shard)
    delivery, slot_journal, byte_journal = submit(
        request_id,
        version,
        geometry,
        output,
        slot_budget,
        byte_budget,
        assembler=assembler,
    )
    return delivery, assembler.receipts(), slot_journal, byte_journal
