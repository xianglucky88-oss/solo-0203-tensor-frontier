"""Validate the user-specified observable order of output labels."""


def validate(output, sizes):
    names = tuple(output)
    if any(not isinstance(name, str) or name not in sizes for name in names) or len(
        set(names)
    ) != len(names):
        raise ValueError("output requires distinct known labels")
    return names
