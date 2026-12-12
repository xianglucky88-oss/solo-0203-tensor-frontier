"""Independent exact-count oracle: brute force for small nets, memoized elimination."""

from .coordinates import indices


def brute_force(factors, sizes, output):
    """Enumerate every global assignment; never shares code with the contraction path."""
    all_axes = tuple(sizes)
    hidden = tuple(axis for axis in all_axes if axis not in output)
    counts = {}
    witnesses = {}
    for output_coord in indices(sizes, output):
        fixed = dict(zip(output, output_coord))
        total = 0
        first = None
        for extra in indices(sizes, hidden):
            assignment = dict(fixed)
            assignment.update(zip(hidden, extra))
            if all(factor.admits(assignment) for factor in factors):
                total += 1
                if first is None:
                    first = dict(assignment)
        counts[output_coord] = total
        witnesses[output_coord] = first
    return counts, witnesses


def _factor_free_axes(factor, fixed):
    return tuple(axis for axis in factor.axes if axis not in fixed)


def memoized_counts(factors, sizes, output):
    memo = {}

    def solve(indices, fixed):
        if not indices:
            return 1, {}
        scope = tuple(
            sorted({axis for i in indices for axis in factors[i].axes if axis in fixed})
        )
        key = (indices, tuple((axis, fixed[axis]) for axis in scope))
        if key in memo:
            return memo[key]
        incidence = {}
        for i in indices:
            for axis in _factor_free_axes(factors[i], fixed):
                incidence[axis] = incidence.get(axis, 0) + 1
        independent = tuple(
            i
            for i in indices
            if all(incidence[axis] == 1 for axis in _factor_free_axes(factors[i], fixed))
        )
        if independent:
            multiplier = 1
            chosen = {}
            independent_set = set(independent)
            for i in independent:
                factor = factors[i]
                completions = [
                    point
                    for point in factor.allowed
                    if all(
                        axis not in fixed or fixed[axis] == value
                        for axis, value in zip(factor.axes, point)
                    )
                ]
                if not completions:
                    memo[key] = (0, {})
                    return memo[key]
                multiplier *= len(completions)
                chosen.update(zip(factor.axes, completions[0]))
            rest = tuple(i for i in indices if i not in independent_set)
            sub_total, sub_witness = solve(rest, fixed)
            result = (multiplier * sub_total, {**chosen, **sub_witness})
            memo[key] = result
            return result
        axis = min(incidence, key=lambda name: (incidence[name], name))
        total = 0
        first = {}
        for value in range(sizes[axis]):
            next_fixed = dict(fixed)
            next_fixed[axis] = value
            remaining = []
            ok = True
            for i in indices:
                factor = factors[i]
                if _factor_free_axes(factor, next_fixed):
                    remaining.append(i)
                elif not factor.admits(next_fixed):
                    ok = False
                    break
            if not ok:
                continue
            sub_total, sub_witness = solve(tuple(remaining), next_fixed)
            total += sub_total
            if sub_total and not first:
                first = dict(sub_witness)
                first[axis] = value
        memo[key] = (total, first)
        return memo[key]

    counts, witnesses = {}, {}
    for output_coord in indices(sizes, output):
        fixed = dict(zip(output, output_coord))
        indices_left = tuple(range(len(factors)))
        total, witness = solve(indices_left, fixed)
        if total:
            witness.update(fixed)
        counts[output_coord] = total
        witnesses[output_coord] = witness if total else None
    return counts, witnesses


def chain_funnel_recurrence(factors, sizes, output, bottleneck):
    """Exact independent oracle for a pinning root feeding a linear factor chain.

    Topology: one pinning factor spans ``(output axis, bottleneck)``; every other
    factor introduces exactly one new chain variable and shares the previous one,
    so the factors form a path beginning at the bottleneck.  Counts are obtained
    from one-dimensional forward messages and never run the contraction kernel.
    """
    factors = tuple(factors)
    if len(output) != 1:
        raise ValueError("funnel oracle expects a single output axis")
    output_axis = output[0]
    pin = next(
        factor
        for factor in factors
        if output_axis in factor.axes and bottleneck in factor.axes
    )
    chain = [factor for factor in factors if factor is not pin]
    owners = {value: set() for value in range(sizes[bottleneck])}
    pin_bottleneck = pin.axes.index(bottleneck)
    pin_output = pin.axes.index(output_axis)
    for point in pin.allowed:
        owners[point[pin_bottleneck]].add(point[pin_output])

    # Forward message over the chain: completions available for each value of the
    # current chain variable, conditioned on a fixed value of the bottleneck.
    def completions(seed):
        pending = list(chain)
        message = {seed: 1}
        current = bottleneck
        seen = set()
        while pending:
            factor = next(
                (item for item in pending if current in item.axes), None
            )
            if factor is None:
                raise ValueError("funnel factors do not form one linear chain")
            nxt_axis = next(
                (
                    axis
                    for axis in factor.axes
                    if axis != current and axis not in seen
                ),
                None,
            )
            head_index = factor.axes.index(current)
            next_index = None if nxt_axis is None else factor.axes.index(nxt_axis)
            propagated = {}
            for point in factor.allowed:
                head = point[head_index]
                if head not in message:
                    continue
                tail = 0 if nxt_axis is None else point[next_index]
                propagated[tail] = propagated.get(tail, 0) + message[head]
            message = propagated
            seen.add(current)
            pending.remove(factor)
            if nxt_axis is None:
                break
            current = nxt_axis
        if pending:
            raise ValueError("funnel factors do not form one linear chain")
        return sum(message.values())

    counts = {}
    for output_value in range(sizes[output_axis]):
        total = 0
        for bottleneck_value, allowed_outputs in owners.items():
            if output_value in allowed_outputs:
                total += completions(bottleneck_value)
        counts[(output_value,)] = total
    return counts
