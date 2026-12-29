import numpy as np

from sddp_distributed.model import (
    InventoryInstance,
    averaged_cut,
    exact_scenario_tree,
    lower_bound,
    solve_stage,
)


def make_instance(n_stages=3):
    demands = tuple(np.array([10.0, 30.0]) for _ in range(n_stages))
    probabilities = tuple(np.array([0.5, 0.5]) for _ in range(n_stages))
    return InventoryInstance(
        demands=demands,
        probabilities=probabilities,
        order_capacity=30.0,
        order_cost=6.0,
        holding_cost=1.0,
        shortage_cost=20.0,
        initial_inventory=0.0,
    )


def test_stage_derivative_matches_finite_difference():
    instance = make_instance()
    incoming = 10.0
    demand = 30.0
    future_cuts = [(20.0, 0.5), (5.0, 0.1)]
    base = solve_stage(
        instance,
        stage=1,
        incoming_inventory=incoming,
        demand=demand,
        future_cuts=future_cuts,
    )
    epsilon = 1e-4
    upper = solve_stage(
        instance,
        stage=1,
        incoming_inventory=incoming + epsilon,
        demand=demand,
        future_cuts=future_cuts,
    )
    lower = solve_stage(
        instance,
        stage=1,
        incoming_inventory=incoming - epsilon,
        demand=demand,
        future_cuts=future_cuts,
    )
    finite_difference = (upper.value - lower.value) / (2.0 * epsilon)
    assert np.isclose(base.slope, finite_difference, rtol=1e-5, atol=1e-7)


def test_zero_and_averaged_cuts_are_lower_bounds():
    instance = make_instance()
    cuts = [[] for _ in range(instance.n_stages + 2)]
    for stage in range(2, instance.n_stages + 1):
        cuts[stage] = [(0.0, 0.0)]
    initial_lower, _ = lower_bound(instance, cuts)

    cut, _ = averaged_cut(
        instance,
        stage=1,
        incoming_states=[0.0, 5.0],
        future_cuts=cuts[3],
    )
    cuts[2].append(cut)
    improved_lower, _ = lower_bound(instance, cuts)
    assert initial_lower <= improved_lower
    assert initial_lower >= 0.0


def test_exact_scenario_tree_is_finite_for_tiny_instance():
    instance = make_instance(n_stages=3)
    exact = exact_scenario_tree(instance)
    assert exact.objective > 0.0
    assert exact.n_nodes == 2 + 4 + 8
    assert exact.n_variables == 3 * exact.n_nodes
