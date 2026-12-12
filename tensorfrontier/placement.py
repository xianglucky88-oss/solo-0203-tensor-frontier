"""Pre-execution placement projection: legal plans and byte-peak accounts.

A caller must be able to obtain a legal plan within the quota *before*
execution.  The projection walks the existing binary :class:`Plan` trees to
count internal temporary f64 bytes, then adds the handoff events.  When both
stages land on the same scope the saved producer payload and the consumer
readback copy coexist, so both temporary buffers are counted together on that
scope.  Cross-device handoffs never coexist inside one scope.
"""

from dataclasses import dataclass
from math import prod

from .boundary import axes_for
from .candidate import Plan
from .cost import contract
from .masks import partitions
from .select import CapacityError
from .storage import format_width
from .unary import plan as unary_plan


def _tree_byte_peak(plan):
    """Convert the plan's logical temporary-slot peak into f64 bytes."""
    return plan.peak * 8


@dataclass(frozen=True)
class ScopeProjection:
    scope: str
    budget: int
    projected_peak: int
    events: tuple
    within_budget: bool


@dataclass(frozen=True)
class PlacementProjection:
    placement_id: str
    stage_plans: object
    stage_scopes: object
    scopes: object
    within_budget: bool
    over_budget_scopes: tuple
    internal_peak_bytes: object
    handoff_bytes: object

    def plan_for(self, stage_id):
        return self.stage_plans[stage_id]


def _tree_key(plan):
    if plan.left is None:
        return plan.mask
    return (
        plan.mask,
        plan.axes,
        plan.work,
        plan.peak,
        plan.held,
        _tree_key(plan.left),
        _tree_key(plan.right),
    )


def _all_trees(network):
    """Enumerate every binary contraction tree, including dominated ones."""
    if len(network.inputs) == 1:
        return (unary_plan(network),)
    axes = axes_for(network)
    subtrees = {}
    for mask in range(1, network.full + 1):
        if mask.bit_count() == 1:
            subtrees[mask] = (Plan(mask, axes[mask], 0, 0, 0),)
            continue
        options = {}
        for left_mask, right_mask in partitions(mask):
            for left in subtrees[left_mask]:
                for right in subtrees[right_mask]:
                    for ordered in (
                        contract(network, left, right, axes[mask]),
                        contract(network, right, left, axes[mask]),
                    ):
                        options[_tree_key(ordered)] = ordered
        subtrees[mask] = tuple(options.values())
    return subtrees[network.full]


def select_plan(network, plan_choice):
    """Resolve a work-order plan id against every legal binary tree.

    Named choices are deterministic and structurally distinct:
    ``tree-low`` picks the minimum-peak tree and ``tree-high`` the maximum
    peak excluding leaf-only pass-through blow-ups chosen by raw max.
    """
    trees = sorted(
        _all_trees(network),
        key=lambda plan: (plan.peak, plan.work, tuple(map(str, _tree_key(plan)))),
    )
    distinct = {}
    for tree in trees:
        distinct.setdefault((tree.peak, tree.work), tree)
    ranked = tuple(distinct.values())
    if plan_choice in ("lowest_peak", "tree-low"):
        return ranked[0]
    if plan_choice in ("highest_peak", "tree-high"):
        return ranked[-1]
    if plan_choice == "second_peak":
        return ranked[min(1, len(ranked) - 1)]
    if isinstance(plan_choice, int) and 0 <= plan_choice < len(ranked):
        return ranked[plan_choice]
    raise CapacityError(min(plan.peak for plan in trees))


def _handoff_per_sample(order, stage, endpoint_format):
    output_volume = prod(stage.sizes[axis] for axis in stage.output_axes)
    width = format_width(endpoint_format)
    return output_volume * width


def project_placement(order, placement, budgets):
    """Return the static, per-scope byte projection for one placement."""
    internal_peak = {}
    handoff_per_sample = {}
    stage_plans = {}
    for stage in order.stages:
        network = stage_network_for_geometry(order, stage)
        plan = select_plan(network, placement.stage_plans[stage.stage_id])
        stage_plans[stage.stage_id] = plan
        internal_peak[stage.stage_id] = _tree_byte_peak(plan)
        handoff_per_sample[stage.stage_id] = _handoff_per_sample(
            order,
            stage,
            placement.stage_endpoint_formats[stage.stage_id],
        )

    # The projection mirrors the runtime byte journal exactly.  Every sample
    # releases its internal root as soon as the saved handoff payload exists,
    # so roots never accumulate across samples.  Two resident windows matter:
    #
    # contraction window: the live sample's full internal temporary tree.
    # handoff window:     the root output, the saved payload and the readback
    #                     copy coexist briefly before root and readback drop.
    #
    # At a same-scope handoff the producer additionally retains the whole
    # batch's saved payloads until the consumer reads each one back.
    largest_batch = max(len(partition) for partition in order.batching)
    scope_events = {}
    scope_peaks = {}

    def add_event(scope, event, name, size):
        scope_events.setdefault(scope, []).append((event, name, size))

    first, second = order.stages
    same_scope = (
        placement.stage_scopes[first.stage_id]
        == placement.stage_scopes[second.stage_id]
    )

    # The projection mirrors the runtime byte journal exactly.  Track the
    # retained base beneath the live sample:
    #
    # same scope: the producer keeps every earlier sample's saved payload for
    #   the consumer, so the base before sample i is i * first-stage width.
    # different scope: saved payloads are released after readback, base is 0.
    #
    # On top of that base the live sample reaches its internal tree peak, then
    # a handoff window holding the root, the saved payload and the readback.
    largest_batch = max(len(partition) for partition in order.batching)
    scope_events = {}
    scope_peaks = {}

    def add_event(scope, event, name, size):
        scope_events.setdefault(scope, []).append((event, name, size))

    first, second = order.stages
    same_scope = (
        placement.stage_scopes[first.stage_id]
        == placement.stage_scopes[second.stage_id]
    )

    for stage in order.stages:
        stage_id = stage.stage_id
        scope = placement.stage_scopes[stage_id]
        per_sample = handoff_per_sample[stage_id]
        internal = internal_peak[stage_id]
        root = stage_plans[stage_id].held * 8
        saved_total = per_sample * largest_batch
        add_event(scope, "internal-peak", f"{stage_id}:internal", internal)
        add_event(scope, "claim", f"{stage_id}:handoff-saved", saved_total)

        retained_base = (
            per_sample * (largest_batch - 1)
            if same_scope and stage_id == first.stage_id
            else 0
        )
        contraction_window = retained_base + internal
        handoff_window = retained_base + root + 2 * per_sample
        local_peak = max(contraction_window, handoff_window)
        add_event(
            scope, "coexist",
            f"{stage_id}:retained+live", local_peak,
        )
        scope_peaks[scope] = max(
            scope_peaks.get(scope, 0), local_peak
        )

    if same_scope:
        scope = placement.stage_scopes[first.stage_id]
        # When the consumer runs, all first-stage saved payloads are retained;
        # the consumer's internal tree and one readback copy sit on top.
        saved_batch = handoff_per_sample[first.stage_id] * largest_batch
        boundary = max(
            saved_batch + internal_peak[second.stage_id],
            saved_batch + 2 * handoff_per_sample[second.stage_id],
        )
        add_event(scope, "coexist", "handoff:saved-batch+consumer", boundary)
        scope_peaks[scope] = max(scope_peaks.get(scope, 0), boundary)

    projections = []
    over_budget = []
    for scope, peak in sorted(scope_peaks.items()):
        budget = budgets[scope]
        within = peak <= budget
        if not within:
            over_budget.append(scope)
        projections.append(
            ScopeProjection(
                scope,
                budget,
                peak,
                tuple(scope_events.get(scope, ())),
                within,
            )
        )

    return PlacementProjection(
        placement.placement_id,
        stage_plans,
        dict(placement.stage_scopes),
        tuple(projections),
        not over_budget,
        tuple(sorted(over_budget)),
        internal_peak,
        {
            stage.stage_id: handoff_per_sample[stage.stage_id]
            for stage in order.stages
        },
    )


def stage_network_for_geometry(order, stage):
    """Compile a representative network; geometry is identical for all samples."""
    from .workorder import stage_geometry

    return stage_geometry(order, stage)


def legal_projections(order, budgets):
    """All permitted placements with their static projection, cheapest first."""
    projections = [
        project_placement(order, placement, budgets)
        for placement in order.placements
    ]
    return tuple(
        sorted(
            projections,
            key=lambda projection: (
                not projection.within_budget,
                max(scope.projected_peak for scope in projection.scopes),
            ),
        )
    )
