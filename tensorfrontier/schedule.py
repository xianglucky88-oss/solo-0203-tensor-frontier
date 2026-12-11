"""Flatten the ordered tree to an auditable postorder operation sequence."""


def operations(plan):
    if plan.left is None:
        return
    yield from operations(plan.left)
    if plan.right is not None:
        yield from operations(plan.right)
    yield plan
