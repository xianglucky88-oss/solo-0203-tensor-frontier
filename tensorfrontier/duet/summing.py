"""Cancellation-safe exact summation.

:func:`math.fsum` raises :class:`OverflowError` when an *intermediate* running
sum leaves the finite range, even when the exact total is finite again due to
cancellation (for example ``[x, x, -x, 0.5x]`` with ``2x`` above max float).

:func:`cancellable_fsum` first tries plain :func:`math.fsum`; on overflow it
falls back to a balanced reduction whose leaves alternate the largest positive
and negative magnitudes, so opposite-signed blocks cancel before either side
can run away.  Every actual addition still goes through :func:`math.fsum`,
preserving its accuracy whenever the exact total itself is representable.
"""

import math


def cancellable_fsum(terms):
    values = list(terms)
    if not values:
        return 0.0
    try:
        return math.fsum(values)
    except OverflowError:
        return _alternating_reduce(values)


def _alternating_reduce(values):
    positives = sorted((v for v in values if v > 0.0), reverse=True)
    negatives = sorted((v for v in values if v < 0.0))
    zeros = [v for v in values if v == 0.0]

    # Interleave largest positives with most negative magnitudes so adjacent
    # leaves tend to cancel in the first reduction round.
    leaves = []
    i = j = 0
    while i < len(positives) or j < len(negatives):
        if i < len(positives):
            leaves.append(positives[i])
            i += 1
        if j < len(negatives):
            leaves.append(negatives[j])
            j += 1

    layer = leaves
    while len(layer) > 1:
        nxt = []
        for k in range(0, len(layer), 2):
            if k + 1 == len(layer):
                nxt.append(layer[k])
                continue
            total = math.fsum((layer[k], layer[k + 1]))
            if not math.isfinite(total):
                # Adjacent pairing still overflowed: split against the next
                # available block rather than keeping an infinite partial.
                if k + 2 < len(layer):
                    try:
                        total = math.fsum(
                            (layer[k], layer[k + 1], layer[k + 2])
                        )
                    except OverflowError:
                        total = float("inf")
                if not math.isfinite(total):
                    raise OverflowError(
                        "non-cancellable overflow in exact summation"
                    )
            nxt.append(total)
        if len(nxt) == len(layer):
            raise OverflowError("non-cancellable overflow in exact summation")
        layer = nxt

    result = math.fsum(layer + zeros)
    if not math.isfinite(result):
        raise OverflowError("non-cancellable overflow in exact summation")
    return result
