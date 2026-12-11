"""Discard dominated subplans whose held result has the same label scope."""


def nondominated(plans):
    best = []
    peak = None
    for plan in sorted(plans, key=lambda p: (p.work, p.peak)):
        if peak is None or plan.peak < peak:
            best.append(plan)
            peak = plan.peak
    return tuple(best)
