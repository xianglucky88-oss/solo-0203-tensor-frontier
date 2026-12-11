"""Enumerate disjoint, unordered nonempty binary cuts of a subset."""


def partitions(mask):
    left = (mask - 1) & mask
    while left:
        right = mask ^ left
        if left < right:
            yield left, right
        left = (left - 1) & mask
