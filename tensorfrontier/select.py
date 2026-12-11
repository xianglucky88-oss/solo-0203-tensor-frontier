"""Select the cheapest feasible plan under a caller's slot budget."""

from .planner import optimize


class CapacityError(ValueError):
    def __init__(self, required):
        self.required = required
        super().__init__(f"at least {required} temporary slots required")


def choose(network, budget):
    if type(budget) is not int or budget < 0:
        raise ValueError("temporary slot budget must be nonnegative")
    points = optimize(network)
    for option in points:
        if option.peak <= budget:
            return option
    raise CapacityError(min(point.peak for point in points))
