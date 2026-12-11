"""Recompute resource peak and detect malformed allocation logs."""


def replay(rows):
    held, peak, live = {}, 0, 0
    for operation, mask, slots, total in rows:
        if operation == "claim" and mask not in held and slots > 0:
            held[mask] = slots
            live += slots
        elif operation == "release" and held.get(mask) == slots:
            del held[mask]
            live -= slots
        else:
            raise ValueError("invalid allocation journal event")
        if total != live:
            raise ValueError("inconsistent live slot count")
        peak = max(peak, live)
    return peak, held
