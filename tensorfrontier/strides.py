"""Build row-major strides from trailing dimension products."""


def row_major(shape):
    strides, length = [], 1
    for size in reversed(shape):
        strides.append(length)
        length *= size
    return tuple(reversed(strides))
