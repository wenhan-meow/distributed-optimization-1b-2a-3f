import numpy as np
import pytest

from sddp_distributed.model import InventoryInstance, exact_scenario_tree
from sddp_distributed.sddp import SDDPConfig, run_sddp


def make_instance():
    return InventoryInstance(
        demands=tuple(np.array([10.0, 30.0]) for _ in range(3)),
        probabilities=tuple(np.array([0.5, 0.5]) for _ in range(3)),
        order_capacity=30.0,
        order_cost=6.0,
        holding_cost=1.0,
        shortage_cost=20.0,
        initial_inventory=0.0,
    )


def make_config(**overrides):
    values = dict(
        name="test",
        workers=1,
        forward_paths=20,
        cut_states=4,
        max_iterations=8,
        ub_every=4,
        target_gap=0.02,
        seed=2026,
        execution="serial",
    )
    values.update(overrides)
    return SDDPConfig(**values)


def test_sddp_keeps_exact_between_bounds():
    instance = make_instance()
    exact = exact_scenario_tree(instance).objective
    result = run_sddp(instance, make_config(target_gap=0.0, max_iterations=5))
    assert not result.reached
    assert result.final_lower_bound <= exact + 1e-6
    assert result.final_upper_bound >= exact - 1e-6
    assert result.final_upper_bound >= result.final_lower_bound


def test_sddp_reaches_small_target_and_tracks_cuts():
    instance = make_instance()
    result = run_sddp(instance, make_config(target_gap=0.02, max_iterations=20))
    assert result.reached
    assert result.relative_gap_at_target <= 0.02
    assert result.cut_count_at_target > 0
    assert result.final_cut_count == result.cut_count_at_target
    assert result.time_to_target is not None
    assert result.upper_bound_at_target >= result.lower_bound_at_target


def test_unreached_run_reports_budget():
    instance = make_instance()
    result = run_sddp(instance, make_config(target_gap=0.0, max_iterations=3))
    assert not result.reached
    assert result.final_iteration == 3
    assert result.iterations_to_target is None


@pytest.mark.parametrize("workers", [2])
def test_process_mode_matches_serial(workers):
    instance = make_instance()
    serial = run_sddp(instance, make_config(target_gap=0.0, max_iterations=3))
    process = run_sddp(
        instance,
        make_config(
            target_gap=0.0,
            max_iterations=3,
            workers=workers,
            execution="process",
        ),
    )
    assert process.final_iteration == serial.final_iteration
    assert np.isclose(process.final_lower_bound, serial.final_lower_bound, rtol=1e-12, atol=1e-12)
    assert np.isclose(process.final_upper_bound, serial.final_upper_bound, rtol=1e-12, atol=1e-12)
    assert process.setup_seconds >= 0.0


def test_invalid_configuration_is_rejected():
    instance = make_instance()
    with pytest.raises(ValueError):
        run_sddp(instance, make_config(workers=0))
    with pytest.raises(ValueError):
        run_sddp(instance, make_config(forward_paths=4, cut_states=5))
    with pytest.raises(ValueError):
        run_sddp(instance, make_config(execution="unknown"))
