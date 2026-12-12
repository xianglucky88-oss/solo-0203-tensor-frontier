"""Build and independently review factor-by-factor witnesses for positive counts.

Inside the contraction tree witnesses stay compact: ``(assignment, factors)``
where ``assignment`` is a sorted tuple of ``(axis, value)`` pairs covering every
factor axis and ``factors`` is a sorted tuple of ``(factor_name, point)`` checks.
Full :class:`Witness` tokens are sealed only for delivered output coordinates.
"""

from dataclasses import dataclass

from .digests import witness_token


@dataclass(frozen=True)
class Witness:
    request_id: str
    version: str
    coordinate: tuple
    assignment: tuple
    factors: tuple
    token: str


def leaf(factor, point):
    assignment = tuple(sorted(zip(factor.axes, point)))
    return assignment, ((factor.name, tuple(point)),)


def merge(left, right):
    values = dict(left[0])
    for axis, value in right[0]:
        values[axis] = value
    assignment = tuple(sorted(values.items()))
    factors = tuple(sorted(left[1] + right[1]))
    return assignment, factors


def seal(request_id, version, output_axes, compact):
    assignment, factors = compact
    values = dict(assignment)
    coordinate = tuple(
        (axis, values[axis]) for axis in output_axes if axis in values
    )
    return Witness(
        request_id,
        version,
        coordinate,
        assignment,
        factors,
        witness_token(request_id, version, coordinate, assignment),
    )


def review(witness, factors, request_id, version, output_axes, coordinate):
    """Recheck every claim; witnesses from other requests, versions or coords fail."""
    if witness is None:
        return False
    if witness.request_id != request_id or witness.version != version:
        return False
    values = dict(witness.assignment)
    expected_coordinate = tuple(values[axis] for axis in output_axes)
    if tuple(witness.coordinate) != tuple(
        zip(output_axes, expected_coordinate)
    ) or expected_coordinate != tuple(coordinate):
        return False
    if witness.token != witness_token(
        request_id, version, witness.coordinate, witness.assignment
    ):
        return False
    assignment = dict(witness.assignment)
    expected_axes = {axis for factor in factors for axis in factor.axes}
    if set(assignment) != expected_axes or len(witness.assignment) != len(expected_axes):
        return False
    if any(not isinstance(value, int) or value < 0 for value in assignment.values()):
        return False
    by_name = {factor.name: factor for factor in factors}
    if len(by_name) != len(factors):
        return False
    if sorted(name for name, _ in witness.factors) != sorted(by_name):
        return False
    for name, point in witness.factors:
        factor = by_name[name]
        if len(point) != len(factor.axes) or point not in factor.members:
            return False
        if any(assignment[axis] != value for axis, value in zip(factor.axes, point)):
            return False
    return True
