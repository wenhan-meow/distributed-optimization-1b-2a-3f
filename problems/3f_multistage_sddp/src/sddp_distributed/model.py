"""Multistage inventory model, stage LPs, and an exact scenario-tree reference."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product

import numpy as np
from scipy.optimize import linprog


@dataclass(frozen=True)
class InventoryInstance:
    """A finite, stagewise-independent multistage inventory instance.

    Demand is observed at the beginning of each stage, then the order and sales
    decisions are made.  Inventory that is not sold is carried at a holding
    cost; unmet demand is lost with a shortage penalty.  The order capacity is
    the same in every stage.
    """

    demands: tuple[np.ndarray, ...]
    probabilities: tuple[np.ndarray, ...]
    order_capacity: float
    order_cost: float
    holding_cost: float
    shortage_cost: float
    initial_inventory: float = 0.0

    def __post_init__(self) -> None:
        if not self.demands:
            raise ValueError("the instance needs at least one stage")
        if len(self.demands) != len(self.probabilities):
            raise ValueError("demands and probabilities must have the same number of stages")
        for demand, probability in zip(self.demands, self.probabilities):
            demand_array = np.asarray(demand, dtype=np.float64)
            probability_array = np.asarray(probability, dtype=np.float64)
            if demand_array.ndim != 1 or probability_array.shape != demand_array.shape:
                raise ValueError("each stage needs matching demand and probability vectors")
            if np.any(demand_array < 0.0):
                raise ValueError("demands must be nonnegative")
            if np.any(probability_array < 0.0) or not np.isclose(probability_array.sum(), 1.0):
                raise ValueError("each stage's probabilities must be nonnegative and sum to one")
        if self.order_capacity <= 0.0:
            raise ValueError("order capacity must be positive")

    @property
    def n_stages(self) -> int:
        return len(self.demands)


@dataclass(frozen=True)
class StageSolution:
    value: float          # stage cost + approximated future cost
    slope: float          # derivative of value with respect to incoming inventory
    order: float
    sales: float
    ending_inventory: float
    stage_cost: float


@dataclass(frozen=True)
class ExactScenarioResult:
    objective: float
    n_nodes: int
    n_variables: int


def solve_stage(
    instance: InventoryInstance,
    *,
    stage: int,
    incoming_inventory: float,
    demand: float,
    future_cuts: list[tuple[float, float]] | tuple[tuple[float, float], ...] = (),
) -> StageSolution:
    """Solve one stage LP for fixed incoming inventory and observed demand.

    The LP variables are ``[q, s, I, theta]`` for nonterminal stages, where
    ``theta`` is the cutting-plane approximation of the next-stage value
    function.  The equality constraint is ``I - q + s = incoming``.  The dual
    multiplier of this equality is the slope used for a Benders cut.
    """
    has_future = bool(future_cuts)
    n_variables = 3 + (1 if has_future else 0)
    objective = np.zeros(n_variables, dtype=np.float64)
    objective[0] = instance.order_cost
    objective[1] = -instance.shortage_cost
    objective[2] = instance.holding_cost
    if has_future:
        objective[3] = 1.0

    equality = np.zeros((1, n_variables), dtype=np.float64)
    equality[0, 0] = -1.0
    equality[0, 1] = 1.0
    equality[0, 2] = 1.0
    rhs_equality = np.array([incoming_inventory], dtype=np.float64)

    inequality_rows: list[np.ndarray] = []
    inequality_rhs: list[float] = []

    sales_bound = np.zeros(n_variables, dtype=np.float64)
    sales_bound[1] = 1.0
    inequality_rows.append(sales_bound)
    inequality_rhs.append(float(demand))

    for intercept, slope in future_cuts:
        row = np.zeros(n_variables, dtype=np.float64)
        row[2] = slope
        row[3] = -1.0
        inequality_rows.append(row)
        # theta - slope * I >= intercept  <=>  slope * I - theta <= -intercept
        inequality_rhs.append(float(-intercept))

    bounds = [
        (0.0, instance.order_capacity),
        (0.0, float(demand)),
        (0.0, None),
    ]
    if has_future:
        bounds.append((None, None))

    result = linprog(
        objective,
        A_ub=np.asarray(inequality_rows, dtype=np.float64),
        b_ub=np.asarray(inequality_rhs, dtype=np.float64),
        A_eq=equality,
        b_eq=rhs_equality,
        bounds=bounds,
        method="highs",
    )
    if not result.success:
        raise RuntimeError(f"stage LP failed at stage {stage}: {result.message}")

    order, sales, ending_inventory = (float(value) for value in result.x[:3])
    value = float(result.fun + instance.shortage_cost * demand)
    stage_cost = float(
        instance.order_cost * order
        + instance.holding_cost * ending_inventory
        + instance.shortage_cost * (demand - sales)
    )
    slope = float(result.eqlin.marginals[0])
    return StageSolution(
        value=value,
        slope=slope,
        order=order,
        sales=sales,
        ending_inventory=ending_inventory,
        stage_cost=stage_cost,
    )


def simulate_path(
    instance: InventoryInstance,
    cuts: list[list[tuple[float, float]]],
    demand_indices: tuple[int, ...],
) -> tuple[float, list[float]]:
    """Follow the current cut policy for one demand path.

    Returns the path cost and the incoming inventory before each stage.
    """
    if len(demand_indices) != instance.n_stages:
        raise ValueError("path length does not match the number of stages")
    inventory = instance.initial_inventory
    total = 0.0
    states: list[float] = []
    for stage, demand_index in enumerate(demand_indices):
        demand = float(instance.demands[stage][demand_index])
        states.append(inventory)
        future_cuts = cuts[stage + 2] if stage + 2 < len(cuts) else []
        solution = solve_stage(
            instance,
            stage=stage,
            incoming_inventory=inventory,
            demand=demand,
            future_cuts=future_cuts,
        )
        total += solution.stage_cost
        inventory = solution.ending_inventory
    return total, states


def sample_path_indices(instance: InventoryInstance, rng: np.random.Generator) -> tuple[int, ...]:
    """Draw one demand path from the stagewise-independent distribution."""
    return tuple(
        int(rng.choice(instance.demands[stage].size, p=instance.probabilities[stage]))
        for stage in range(instance.n_stages)
    )


def sample_policy_path(
    instance: InventoryInstance,
    cuts: list[list[tuple[float, float]]],
    rng: np.random.Generator,
) -> tuple[float, list[float], tuple[int, ...]]:
    indices = sample_path_indices(instance, rng)
    cost, states = simulate_path(instance, cuts, indices)
    return cost, states, indices


def enumerate_demand_paths(instance: InventoryInstance) -> tuple[list[tuple[int, ...]], np.ndarray]:
    """Enumerate all finite demand paths and their probabilities."""
    choices = [range(demand.size) for demand in instance.demands]
    paths = list(product(*choices))
    probabilities = np.empty(len(paths), dtype=np.float64)
    for index, path in enumerate(paths):
        probability = 1.0
        for stage, realization in enumerate(path):
            probability *= float(instance.probabilities[stage][realization])
        probabilities[index] = probability
    return paths, probabilities


def averaged_cut(
    instance: InventoryInstance,
    *,
    stage: int,
    incoming_states: list[float] | np.ndarray,
    future_cuts: list[tuple[float, float]] | tuple[tuple[float, float], ...],
) -> tuple[tuple[float, float], int]:
    """Return one valid averaged Benders cut and the number of stage LP solves.

    Each incoming state and each demand realization gives a valid conditional
    cut.  Both averaging over the demand distribution and averaging over trial
    states preserve validity because all inequalities hold globally.
    """
    if len(incoming_states) == 0:
        raise ValueError("at least one incoming state is required")
    intercept_sum = 0.0
    slope_sum = 0.0
    demand_values = instance.demands[stage]
    demand_probabilities = instance.probabilities[stage]
    for incoming in incoming_states:
        for demand, probability in zip(demand_values, demand_probabilities):
            solution = solve_stage(
                instance,
                stage=stage,
                incoming_inventory=float(incoming),
                demand=float(demand),
                future_cuts=future_cuts,
            )
            intercept_sum += float(probability) * (solution.value - solution.slope * float(incoming))
            slope_sum += float(probability) * solution.slope
    count = len(incoming_states)
    return (intercept_sum / count, slope_sum / count), count * demand_values.size


def lower_bound(
    instance: InventoryInstance,
    cuts: list[list[tuple[float, float]]],
) -> tuple[float, int]:
    """Cutting-plane lower bound at the initial inventory.

    The first-stage demand is averaged exactly over the finite distribution.
    """
    future_cuts = cuts[2] if len(cuts) > 2 else []
    value = 0.0
    for demand, probability in zip(instance.demands[0], instance.probabilities[0]):
        solution = solve_stage(
            instance,
            stage=0,
            incoming_inventory=instance.initial_inventory,
            demand=float(demand),
            future_cuts=future_cuts,
        )
        value += float(probability) * solution.value
    return float(value), instance.demands[0].size


def exact_scenario_tree(instance: InventoryInstance) -> ExactScenarioResult:
    """Solve the deterministic equivalent over the full finite scenario tree."""
    nodes: list[tuple[int, int, float]] = []
    previous: list[int] = []
    for demand in instance.demands[0]:
        nodes.append((0, -1, float(demand)))
        previous.append(len(nodes) - 1)
    for stage in range(1, instance.n_stages):
        current: list[int] = []
        for parent in previous:
            for demand in instance.demands[stage]:
                nodes.append((stage, parent, float(demand)))
                current.append(len(nodes) - 1)
        previous = current

    n_nodes = len(nodes)
    n_variables = 3 * n_nodes
    objective = np.zeros(n_variables, dtype=np.float64)
    equality = np.zeros((n_nodes, n_variables), dtype=np.float64)
    rhs_equality = np.zeros(n_nodes, dtype=np.float64)
    inequality = np.zeros((n_nodes, n_variables), dtype=np.float64)
    rhs_inequality = np.zeros(n_nodes, dtype=np.float64)
    bounds: list[tuple[float | None, float | None]] = []
    node_probability: dict[int, float] = {}
    index_by_value = [
        {float(value): index for index, value in enumerate(demand)}
        for demand in instance.demands
    ]

    for node_index, (stage, parent, demand) in enumerate(nodes):
        if stage == 0:
            probability = float(
                instance.probabilities[0][index_by_value[0][demand]]
            )
        else:
            probability = node_probability[parent] * float(
                instance.probabilities[stage][index_by_value[stage][demand]]
            )
        node_probability[node_index] = probability

        objective[3 * node_index] = probability * instance.order_cost
        objective[3 * node_index + 1] = -probability * instance.shortage_cost
        objective[3 * node_index + 2] = probability * instance.holding_cost

        equality[node_index, 3 * node_index] = -1.0
        equality[node_index, 3 * node_index + 1] = 1.0
        equality[node_index, 3 * node_index + 2] = 1.0
        if parent >= 0:
            equality[node_index, 3 * parent + 2] = -1.0

        inequality[node_index, 3 * node_index + 1] = 1.0
        rhs_inequality[node_index] = demand
        bounds.extend(
            [
                (0.0, instance.order_capacity),
                (0.0, demand),
                (0.0, None),
            ]
        )

    constant = sum(
        node_probability[index] * instance.shortage_cost * demand
        for index, (_, _, demand) in enumerate(nodes)
    )
    result = linprog(
        objective,
        A_ub=inequality,
        b_ub=rhs_inequality,
        A_eq=equality,
        b_eq=rhs_equality,
        bounds=bounds,
        method="highs",
    )
    if not result.success:
        raise RuntimeError(f"exact scenario-tree LP failed: {result.message}")
    return ExactScenarioResult(
        objective=float(result.fun + constant),
        n_nodes=n_nodes,
        n_variables=n_variables,
    )
