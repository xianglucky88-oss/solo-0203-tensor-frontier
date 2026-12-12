"""Split a versioned factor relation into numbered shards with slice ownership."""

from dataclasses import dataclass
from math import prod


@dataclass(frozen=True)
class Shard:
    factor: str
    version: str
    piece: int
    piece_count: int
    axes: tuple
    shape: tuple
    tuples: tuple
    slice_axis: object
    slice_range: tuple

    @property
    def key(self):
        return self.factor, self.version, self.piece

    def owns(self, point):
        if self.slice_axis is None:
            return True
        index = self.axes.index(self.slice_axis)
        low, high = self.slice_range
        return low <= point[index] < high


def cut(factor, version, *, piece_count=1, split_axis=None):
    if type(piece_count) is not int or piece_count < 1:
        raise ValueError("piece_count must be a positive integer")
    if split_axis is None or piece_count == 1:
        return (
            Shard(
                factor.name,
                version,
                0,
                1,
                factor.axes,
                factor.shape,
                factor.allowed,
                None,
                (0, factor.volume),
            ),
        )
    if split_axis not in factor.axes:
        raise ValueError("split axis must belong to the factor")
    index = factor.axes.index(split_axis)
    extent = factor.shape[index]
    if piece_count > extent:
        raise ValueError("more pieces than split-axis values")
    base, extra = divmod(extent, piece_count)
    low, shards = 0, []
    for piece in range(piece_count):
        width = base + (1 if piece < extra else 0)
        high = low + width
        points = tuple(
            point for point in factor.allowed if low <= point[index] < high
        )
        shards.append(
            Shard(
                factor.name,
                version,
                piece,
                piece_count,
                factor.axes,
                factor.shape,
                points,
                split_axis,
                (low, high),
            )
        )
        low = high
    return tuple(shards)


def layout_full(factor, version):
    return cut(factor, version, piece_count=1)


def layout_split(factor, version, piece_count):
    axes = factor.axes
    return cut(factor, version, piece_count=piece_count, split_axis=axes[0])


def layout_span(shard):
    if shard.slice_axis is None:
        return prod(shard.shape)
    low, high = shard.slice_range
    kept = high - low
    index = shard.axes.index(shard.slice_axis)
    return prod(
        size if i != index else kept for i, size in enumerate(shard.shape)
    )
