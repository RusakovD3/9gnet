from collections import Counter
from copy import deepcopy
from functools import lru_cache
import math

import networkx as nx
import numpy as np
import pytest

from src.gnet9.attacks import (
    active_attack_events,
    attack_catalog,
    predictive_demo_weibull_schedule,
    predictive_demo_mixed_schedule,
)
from src.gnet9.constants import SUBSCRIBER_COUNT
from src.gnet9.dynamics import DynamicsConfig, simulate_stationary_dynamics
from src.gnet9.koopman import (
    KoopmanOnlineAnalyzer,
    _discrete_lyapunov_matrix,
    forecast_horizon_steps_for_sample_period,
)
from src.gnet9.metrics import (
    directed_hausdorff_distance,
    hausdorff_distance,
    prepare_state_hausdorff_reference,
    state_tensor_hausdorff_view,
)
from src.gnet9.packet_simulator import simulate_packet_snapshot
from src.gnet9.routing import path_uses_only_data_plane_transit
from src.gnet9.topology_builder import GNetBaselineBuilder


MODEL = GNetBaselineBuilder().build()


@lru_cache(maxsize=1)
def _predictive_dynamics():
    return simulate_stationary_dynamics(
        MODEL,
        DynamicsConfig(
            step_seconds=2,
            step_count=60,
            snapshot_detail="summary",
            packet_detail="flows",
            attack_scenario="predictive-demo",
            attack_seed=42,
        ),
    )


def test_predictive_catalog_is_weighted_reproducible_and_uses_l1_sources() -> None:
    kwargs = dict(seed=42, step_seconds=2, step_count=60)
    first = attack_catalog(MODEL, "predictive-demo", **kwargs)
    second = attack_catalog(MODEL, "predictive-demo", **kwargs)
    assert first == second
    # Вейбулловский renewal-процесс имеет переменное число приходов в конечном
    # окне. Для seed=42 первые семь позиций покрывают все виды.
    assert 1 <= len(first) <= 9
    assert Counter(item["kind"] for item in first) == {
        "dos": 1, "ddos": 1, "syn_flood": 1, "power_attack": 1, "brute_force": 1,
        "dns_flood": 1, "application_flood": 1,
    }
    assert {item["scenario_weight_origin"] for item in first} == {"scenario_assumption"}
    assert sum(item["scenario_weight"] for item in first) == pytest.approx(1.0)
    assert {item["scenario_weight_semantics"] for item in first} == {"realized_event_mass"}
    assert {item["kind"]: item["kind_weight"] for item in first} == {
        "dos": 3 / 9,
        "ddos": 1 / 9,
        "syn_flood": 1 / 9,
        "dns_flood": 1 / 9,
        "application_flood": 1 / 9,
        "power_attack": 1 / 9,
        "brute_force": 1 / 9,
    }
    assert all(
        MODEL.graph.nodes[source]["level"] == "L1"
        and MODEL.graph.nodes[source]["sla_grade"] == "bronze"
        for item in first
        for source in item["ingress_nodes"]
    )
    assert all(len(item["ingress_nodes"]) == 1 for item in first if item["kind"] == "dos")
    assert all(not item["ingress_nodes"] for item in first if item["kind"] == "power_attack")
    assert all(
        MODEL.graph.nodes[item["target_id"]]["role"] in {"core-router", "aggregation-switch", "service-server"}
        for item in first if item["kind"] == "power_attack"
    )
    assert {item["mitre_semantics"] for item in first} == {
        "behavior_taxonomy_not_a_universal_numeric_rate_standard; "
        "a separately-labelled procedure-example value may be used where available"
    }
    assert all(item["mitre_url"].startswith("https://attack.mitre.org/techniques/") for item in first)
    expected_mitre = {
        "dos": "T1498.001",
        "ddos": "T1498.002",
        "syn_flood": "T1499.001",
        "dns_flood": "T1499.002",
        "application_flood": "T1499.003",
        "power_attack": "T0831",
        "brute_force": "T1110.001",
    }
    assert all(item["mitre_technique_id"] == expected_mitre[item["kind"]] for item in first)
    power = next(item for item in first if item["kind"] == "power_attack")
    assert "T1078" in power["related_technique_ids"]
    assert "T0826" in power["related_technique_ids"]
    assert power["power_failure_mode"] == "brownout_feed_loss"


def test_attack_effect_is_normalized_by_path_and_target_resource() -> None:
    catalog = attack_catalog(MODEL, "predictive-demo", seed=42, step_seconds=2, step_count=60)
    onset_by_id = {item["attack_id"]: item["temporal"]["start_step"] for item in catalog}
    events = [
        event
        for item in catalog
        for event in active_attack_events(
            MODEL,
            "predictive-demo",
            step_index=onset_by_id[item["attack_id"]],
            time_seconds=onset_by_id[item["attack_id"]] * 2,
            step_seconds=2,
            step_count=60,
            seed=42,
        )
        if event["attack_id"] == item["attack_id"]
    ]
    assert events
    assert all(event["convergence_capacity_mbps"] > 0.0 for event in events)
    assert all(0.0 <= event["target_resource_pressure"] <= 1.0 for event in events)
    assert all(event["target_resource_budget_origin"] == "gnet9_calibrated_scenario_assumption" for event in events)
    assert all(event["technical"]["on_wire_size_bytes"] == 84 for event in events if event["kind"] == "syn_flood")


def test_weibull_renewal_schedule_is_reproducible_bounded_and_exported() -> None:
    first = predictive_demo_weibull_schedule(seed=42, step_seconds=2, step_count=60)
    second = predictive_demo_weibull_schedule(seed=42, step_seconds=2, step_count=60)
    other_seed = predictive_demo_weibull_schedule(seed=43, step_seconds=2, step_count=60)
    assert first == second
    assert first.raw_interarrival_seconds != other_seed.raw_interarrival_seconds
    assert first.distribution == "weibull"
    assert first.value_origin == "seeded_weibull_renewal_scenario_assumption"
    assert first.conditioning == "finite_window_right_censoring_or_safety_cap_without_rescaling"
    assert first.generation_method == "inverse_cdf_iid_renewal_until_window_end_or_safety_cap"
    assert first.raw_intervals_are_iid_weibull is True
    assert first.realized_intervals_are_iid_weibull is False
    assert first.parameter_estimation_status == "not_fitted_to_operator_incident_data"
    assert 1 <= len(first.realized_start_steps) <= first.maximum_event_count
    assert tuple(sorted(first.realized_start_steps)) == first.realized_start_steps
    assert len(set(first.realized_start_steps)) == len(first.realized_start_steps)
    assert first.realized_start_steps[-1] < 60
    assert all(value > 0 and value % 2 == 0 for value in first.realized_interarrival_seconds)
    assert sum(first.realized_interarrival_seconds) <= (
        first.window_end_step - first.window_origin_step
    ) * 2
    assert first.conditioning_scale_factor == 1.0
    assert first.right_censored_interarrival_seconds is not None
    assert first.termination_reason == "right_censored_at_window_end"
    assert len(first.raw_interarrival_seconds) == len(first.realized_interarrival_seconds)
    assert all(value > 0.0 for value in first.realized_hazard_per_second)
    assert all(0.0 < value < 1.0 for value in first.realized_survival_probability)

    catalog = attack_catalog(MODEL, "predictive-demo", seed=42, step_seconds=2, step_count=60)
    mixed = predictive_demo_mixed_schedule(seed=42, step_seconds=2, step_count=60)
    assert tuple(item["temporal"]["start_step"] for item in catalog) == mixed.realized_start_steps
    assert tuple(item["arrival_shape"] for item in catalog) == mixed.event_shapes
    assert tuple(item["arrival_interval_seconds"] for item in catalog) == mixed.realized_interarrival_seconds


def test_weibull_schedule_respects_arbitrary_positive_step_duration() -> None:
    for step_seconds, step_count in ((1, 100), (3, 48), (5, 30)):
        schedule = predictive_demo_weibull_schedule(
            seed=17,
            step_seconds=step_seconds,
            step_count=step_count,
        )
        assert 1 <= len(schedule.realized_start_steps) <= schedule.maximum_event_count
        assert schedule.realized_start_steps[-1] <= step_count - 3
        assert all(
            interval > 0 and interval % step_seconds == 0
            for interval in schedule.realized_interarrival_seconds
        )


def test_observed_tensor_overlay_reacts_without_mutating_t0_graph() -> None:
    dynamics = _predictive_dynamics()
    snapshots = dynamics["snapshots"]
    t0_overlay = snapshots[0]["tensor_state"]["overlay"]
    assert t0_overlay["mode"] == "non_mutating_observed_telemetry_overlay"
    assert {"L0", "L1", "EDGE"}.issubset(t0_overlay["updated_levels"])
    assert t0_overlay["structurally_invariant_levels"] == ["L3", "L4", "L5", "L8"]

    l2_attack_snapshots = [
        snapshot
        for snapshot in snapshots
        if any(
            event.get("target_id") in MODEL.graph
            and MODEL.graph.nodes[event["target_id"]].get("level") == "L2"
            for event in snapshot["attacks"].get("events", [])
        )
    ]
    assert l2_attack_snapshots
    assert any(
        "L2" in snapshot["tensor_state"]["overlay"]["updated_levels"]
        for snapshot in l2_attack_snapshots
    )
    assert any(
        snapshot["arbitrator"]["level_metric_aggregates"]["L2"]["metrics"]["cpu_load_percent"]["max"]
        > snapshots[0]["arbitrator"]["level_metric_aggregates"]["L2"]["metrics"]["cpu_load_percent"]["max"]
        for snapshot in l2_attack_snapshots
    )

    power_snapshots = [
        snapshot for snapshot in snapshots
        if snapshot["attacks"].get("power_runtime_state")
    ]
    assert power_snapshots
    assert any(
        "L6" in snapshot["tensor_state"]["overlay"]["updated_levels"]
        for snapshot in power_snapshots
    )

    # Overlay хранится в снимке; исходный StateTensor графа остаётся эталонным.
    c1_cpu = MODEL.graph.nodes["C1"]["tensor"].data[
        MODEL.graph.nodes["C1"]["tensor"].metric_index["cpu_load_percent"]
    ]
    assert float(c1_cpu) in {16.0, 16.8}


def test_koopman_exports_energy_metric_with_matching_operator_revision() -> None:
    dynamics = _predictive_dynamics()
    for snapshot in dynamics["snapshots"]:
        koopman = snapshot["koopman"]
        assert koopman["finite_time_metric_semantics"].endswith(
            "not_maximal_nonlinear_ftle"
        )
        assert koopman["finite_time_energy_growth_rate_per_second"] == koopman[
            "finite_time_lyapunov_exponent"
        ]
        assert isinstance(
            koopman["lyapunov_basis_rebased_after_operator_update"],
            bool,
        )
        assert koopman["observed_operator_fingerprint"] == koopman[
            "operator_fingerprint_used"
        ]
        assert koopman["lyapunov_matrix_fingerprint"] == koopman[
            "lyapunov_matrix_fingerprint_used"
        ]
        assert koopman["lyapunov_solver"]["operator_revision"] == koopman[
            "operator_revision_used"
        ]
        assert koopman["lyapunov_solver"]["method"] == "diagonal_closed_form"
        assert koopman["operator_revision_after_update"] == (
            koopman["operator_revision_used"]
            + int(koopman["update_applied_for_next_step"])
        )
        analysis = snapshot["arbitrator"]["analysis"]
        assert analysis["koopman_operator_revision_used"] == koopman[
            "operator_revision_used"
        ]
        assert analysis["koopman_operator_revision_after_update"] == koopman[
            "operator_revision_after_update"
        ]
        assert analysis["koopman_update_applied_for_next_step"] == koopman[
            "update_applied_for_next_step"
        ]


def test_koopman_horizon_discretization_never_rounds_above_twenty_seconds() -> None:
    expected = {
        1: (20, 20),
        2: (10, 20),
        3: (6, 18),
        6: (3, 18),
        7: (2, 14),
        20: (1, 20),
    }
    for step_seconds, (step_count, horizon_seconds) in expected.items():
        actual_steps = forecast_horizon_steps_for_sample_period(step_seconds)
        assert actual_steps == step_count
        assert actual_steps * step_seconds == horizon_seconds <= 20

    # При более редкой телеметрии подшага <=20 с не существует: явно остаётся
    # один coarse-step, а экспорт помечает превышение конфигурационного лимита.
    assert forecast_horizon_steps_for_sample_period(21) == 1
    assert forecast_horizon_steps_for_sample_period(24) == 1


def test_koopman_snapshot_uses_one_frozen_operator_revision() -> None:
    """Online update текущего перехода должен влиять лишь на следующий шаг."""
    baseline = simulate_stationary_dynamics(
        MODEL,
        DynamicsConfig(
            step_seconds=2,
            step_count=0,
            snapshot_detail="summary",
            packet_detail="summary",
            attack_scenario="none",
        ),
    )
    state = baseline["snapshots"][0]["state_vector"]
    analyzer = KoopmanOnlineAnalyzer.from_t0(MODEL, state, step_seconds=2)
    no_attack = {"scenario": "none", "events": [], "routing": {}}

    previous_state = {
        "metric_names": list(state["metric_names"]),
        "vector": list(state["vector"]),
    }
    # Однокоординатная вариация с RMS 0,007 остаётся здоровой, но является
    # информативным ненулевым входом для ковариаций online DMD.
    normalized_offset = 0.007 * len(state["metric_names"]) ** 0.5
    previous_state["vector"][0] += float(analyzer.scale_vector[0]) * normalized_offset
    first = analyzer.analyze_step(
        MODEL,
        previous_state,
        attack_state=no_attack,
        step_index=0,
        time_seconds=0,
    )
    perturbed = {
        "metric_names": list(state["metric_names"]),
        "vector": list(state["vector"]),
    }
    # Следующее малое номинальное отклонение обновляет DMD, но не затрагивает
    # OBS.* признаки угрозы и не должно создавать предупреждение.
    perturbed["vector"][0] += (
        float(analyzer.scale_vector[0]) * normalized_offset * 1.15
    )
    updated = analyzer.analyze_step(
        MODEL,
        perturbed,
        attack_state=no_attack,
        step_index=1,
        time_seconds=2,
    )

    assert updated["update_applied_for_next_step"] is True
    assert updated["operator_revision_used"] == first["operator_revision_after_update"] == 0
    assert updated["operator_revision_after_update"] == 1
    assert updated["operator_update_effective_from_step"] == 2
    assert updated["online_baseline_update_semantics"] == "committed_for_next_step_only"
    assert updated["observed_operator_fingerprint"] == updated["operator_fingerprint_used"]
    assert updated["lyapunov_matrix_fingerprint"] == updated["lyapunov_matrix_fingerprint_used"]
    assert updated["lyapunov_solver"]["operator_revision"] == updated["operator_revision_used"]
    assert updated["lyapunov_solver_after_update"]["operator_revision"] == updated[
        "operator_revision_after_update"
    ]
    assert updated["lyapunov_solver_after_update"]["effective_from_step"] == 2

    next_step = analyzer.analyze_step(
        MODEL,
        perturbed,
        attack_state=no_attack,
        step_index=2,
        time_seconds=4,
    )
    assert next_step["operator_revision_used"] == updated["operator_revision_after_update"]
    assert next_step["operator_fingerprint_used"] == updated["operator_fingerprint_after_update"]
    assert next_step["lyapunov_matrix_fingerprint_used"] == updated[
        "lyapunov_matrix_fingerprint_after_update"
    ]
    assert next_step["lyapunov_basis_rebased_after_operator_update"] is True


def test_power_brownout_ride_through_does_not_manufacture_an_outage() -> None:
    dynamics = _predictive_dynamics()
    snapshot = next(
        item for item in dynamics["snapshots"]
        if any(
            event["kind"] == "power_attack"
            and MODEL.graph.nodes[event["target_id"]].get("role") == "aggregation-switch"
            for event in item["attacks"]["events"]
        )
    )
    event = next(
        event for event in snapshot["attacks"]["events"]
        if event["kind"] == "power_attack"
        and MODEL.graph.nodes[event["target_id"]].get("role") == "aggregation-switch"
    )
    target = event["target_id"]
    runtime = next(
        item for item in snapshot["attacks"]["power_runtime_state"]
        if item["target_id"] == target
    )
    assert runtime["ride_through_active"] is True
    assert runtime["service_availability_ratio"] == 1.0
    observation = next(
        item for item in snapshot["attacks"]["target_observations"]
        if item["target_id"] == target
    )
    assert observation["estimated_availability_ratio"] == 1.0
    assert observation["estimated_power_availability_ratio"] == 1.0


def test_transport_connectivity_and_single_subscriber_access_are_explicit() -> None:
    l2_nodes = [node for node, attrs in MODEL.graph.nodes(data=True) if attrs.get("level") == "L2"]
    backbone = MODEL.graph.subgraph(
        [
            node
            for node in l2_nodes
            if MODEL.graph.nodes[node].get("role") in {"core-router", "aggregation-switch"}
        ]
    )
    assert nx.node_connectivity(backbone) == 3
    assert nx.edge_connectivity(backbone) == 3
    assert max(dict(backbone.degree()).values()) <= 6
    access_nodes = [
        node
        for node in l2_nodes
        if MODEL.graph.nodes[node].get("role") in {"radio-access-node", "optical-line-terminal"}
    ]
    assert access_nodes
    assert all(
        sum(
            1
            for neighbor in MODEL.graph.neighbors(node)
            if MODEL.graph.nodes[neighbor].get("role") == "aggregation-switch"
        )
        >= 2
        for node in access_nodes
    )
    subscribers = [
        (node, attrs) for node, attrs in MODEL.graph.nodes(data=True)
        if attrs.get("level") == "L1"
    ]
    assert len(subscribers) == SUBSCRIBER_COUNT
    assert all(MODEL.graph.degree(node) == 1 for node, _ in subscribers)
    assert all(
        set(MODEL.graph.neighbors(node)) == {attrs["home_access"]}
        for node, attrs in subscribers
    )
    assert all(
        not {"secondary_access", "tertiary_access", "resilient_access_mode"} & set(attrs)
        for _, attrs in subscribers
    )
    for node, attrs in subscribers:
        edge = MODEL.graph.edges[node, attrs["home_access"]]
        assert edge["access_role"] == "primary"
        assert edge["standby"] is False
        assert edge["consumes_c9500_physical_port"] is False
    ideal = _predictive_dynamics()["ideal_t0"]["metrics"]
    assert ideal["single_access_subscriber_count"] == SUBSCRIBER_COUNT
    assert ideal["service_standby_replica_count"] == 18
    assert ideal["l2_node_connectivity"] == 3
    assert ideal["maximum_l2_backbone_degree"] <= 6
    assert ideal["minimum_access_uplink_count"] >= 2


def test_lyapunov_and_koopman_react_to_controlled_configuration() -> None:
    dynamics = _predictive_dynamics()
    snapshots = dynamics["snapshots"]
    assert snapshots[0]["koopman"]["lyapunov_value"] == 0.0
    assert any(snapshot["koopman"]["lyapunov_value"] > 0.0 for snapshot in snapshots[1:])
    assert any(snapshot["koopman"]["lyapunov_derivative_per_second"] < 0.0 for snapshot in snapshots[1:])
    assert any(snapshot["koopman"]["lyapunov_remap_pressure"] > 0.0 for snapshot in snapshots[1:])
    assert all(
        snapshot["arbitrator"]["analysis"]["remap_pressure"]
        >= snapshot["koopman"]["lyapunov_remap_pressure"]
        for snapshot in snapshots
    )
    assert all(snapshot["attacks"]["route_observation"]["normalized_distance"] == 0.0 for snapshot in snapshots)
    route_metric = snapshots[0]["attacks"]["route_observation"]
    assert route_metric["maximum_edge_jaccard_distance"] == 0.0
    assert route_metric["maximum_latency_stretch_ratio"] == 1.0
    assert route_metric["normalization_scale_ms"] > 0.0
    assert "endpoint_attachments" in route_metric["normalization_scale_semantics"]
    assert snapshots[0]["koopman"]["threat_proximity"]["is_hausdorff_metric"] is False
    assert snapshots[0]["koopman"]["threat_proximity"]["normalization_scale_ms"] > 0.0


def test_seed_changes_reachable_server_power_and_dos_targets() -> None:
    odd = attack_catalog(MODEL, "predictive-demo", seed=43, step_seconds=2, step_count=60)
    power = next(item for item in odd if item["kind"] == "power_attack")
    assert MODEL.graph.nodes[power["target_id"]]["role"] == "service-server"
    assert power["power_failure_mode"] == "cyber_shutdown"
    assert power["mitre_technique_id"] == "T1529"
    assert {"T1078", "T0826"}.issubset(power["related_technique_ids"])
    dos_roles = {MODEL.graph.nodes[item["target_id"]]["role"] for item in odd if item["kind"] == "dos"}
    assert {"core-router", "aggregation-switch", "service-server"}.issubset(dos_roles)


def test_online_dmd_recovers_independent_decay_and_preserves_unmeasured_prior() -> None:
    state = {"metric_names": ["L2.cpu_load_percent.max", "EDGE.utilization.mean", "L1.sla_margin.min"],
             "vector": [15., .25, 1.]}
    analyzer = KoopmanOnlineAnalyzer.from_t0(MODEL, state, step_seconds=2)
    prior = analyzer.ideal_operator.copy()
    for previous in (np.array([2., 4., 0.]), np.array([4., -2., 0.])):
        analyzer._update_observed_operator(previous, previous * [.5, .75, 1.])
    expected = np.diag([.5, .75, prior[2, 2]])
    # На каждой измеренной оси сумма квадратов входа 20; вклад априорных данных < 0,000005.
    np.testing.assert_allclose(analyzer.observed_operator, expected, atol=5e-6, rtol=0.)
    np.testing.assert_array_equal(analyzer.ideal_operator, prior)


def test_discrete_lyapunov_solver_matches_diagonal_closed_form() -> None:
    """Для диагональной K решение P известно: P_ii = 1 / (1 - K_ii**2)."""
    operator = np.diag([0.50, 0.80, 0.95])
    expected = np.diag(1.0 / (1.0 - np.diag(operator) ** 2))

    matrix, iterations, residual = _discrete_lyapunov_matrix(operator)

    assert iterations == 0
    assert residual < 1e-9
    assert np.allclose(matrix, expected, rtol=1e-10, atol=1e-10)
    assert np.all(np.linalg.eigvalsh(matrix) > 0.0)


def test_coupled_lyapunov_uses_full_operator():
    # K² = 0, поэтому P = I + KᵀK.
    k = np.array([[0., .5], [0., 0.]])
    matrix, iterations, residual = _discrete_lyapunov_matrix(k)
    np.testing.assert_allclose(matrix, np.diag([1., 1.25]))
    assert iterations > 0 and residual < 1e-12


def test_hausdorff_functions_match_an_elementary_geometry() -> None:
    left = [(0.0, 0.0), (2.0, 0.0)]
    right = [(0.0, 0.0), (5.0, 0.0)]

    assert directed_hausdorff_distance(left, right) == 2.0
    assert directed_hausdorff_distance(right, left) == 3.0
    assert hausdorff_distance(left, right) == 3.0
    assert hausdorff_distance([], []) == 0.0
    assert math.isinf(hausdorff_distance(left, []))
    assert directed_hausdorff_distance([], right) == 0.0
    assert math.isinf(directed_hausdorff_distance(left, []))


def test_sparse_state_hausdorff_is_zero_at_t0_and_grows_with_drift() -> None:
    reference = {
        "by_level": {
            "L1": [
                {
                    "scope": "node",
                    "node_id": "M1_01",
                    "tensor_name": "state",
                    "level": "L1",
                    "metrics": {"sla_margin": 0.50},
                    "units": {"sla_margin": "ratio"},
                }
            ]
        }
    }
    current = {
        "by_level": {
            "L1": [
                {
                    "scope": "node",
                    "node_id": "M1_01",
                    "tensor_name": "state",
                    "level": "L1",
                    "metrics": {"sla_margin": 0.20},
                    "units": {"sla_margin": "ratio"},
                }
            ]
        }
    }
    baseline = state_tensor_hausdorff_view(reference, reference, time_index=0)
    drift = state_tensor_hausdorff_view(reference, current, time_index=1)
    cached_drift = state_tensor_hausdorff_view(
        reference,
        current,
        time_index=1,
        prepared_reference=prepare_state_hausdorff_reference(reference),
    )
    assert baseline["distance"] == 0.0
    assert baseline["higher_is_worse"] is True
    assert drift["distance"] > baseline["distance"]
    assert cached_drift == drift
    assert drift["directed_t0_to_current"] == drift["directed_current_to_t0"]
    assert drift["witnesses"]["t0_to_current_tensor_id"] == "node:M1_01:state"


@pytest.mark.parametrize("measurements, forward, reverse, witness", [
    ([("B", 25), ("A", 0)], 10, 25, "B"),
    ([("C", 25), ("A", 2)], 12, 35, "C"),
    ([("C", 3)], 13, 13, "C"),
])
def test_state_distance_for_large_drift_and_changed_labels(measurements, forward, reverse, witness):
    def state(rows):
        return {"by_level": {"L1": [{"node_id": node, "metrics": {"x": x}} for node, x in rows]}}

    view = state_tensor_hausdorff_view(state([("A", 0), ("B", 0)]), state(measurements), time_index=1)
    assert view["directed_t0_to_current"] == forward
    assert view["directed_current_to_t0"] == reverse
    assert view["coordinate_hausdorff_distance"] == max(forward, reverse)
    assert view["witnesses"]["current_to_t0_tensor_id"] == f"node:{witness}:tensor"


def test_exported_weibull_hazard_and_survival_match_declared_formulas() -> None:
    schedule = predictive_demo_weibull_schedule(
        seed=42,
        step_seconds=2,
        step_count=60,
    )
    shape = schedule.shape
    scale = schedule.scale_seconds

    for interval, hazard, survival in zip(
        schedule.raw_interarrival_seconds,
        schedule.realized_hazard_per_second,
        schedule.realized_survival_probability,
        strict=True,
    ):
        expected_hazard = shape / scale * (interval / scale) ** (shape - 1.0)
        expected_survival = math.exp(-((interval / scale) ** shape))
        assert math.isclose(hazard, expected_hazard, rel_tol=2e-6, abs_tol=1e-9)
        assert math.isclose(survival, expected_survival, rel_tol=2e-6, abs_tol=1e-9)


def test_single_outlying_sensor_can_saturate_distance_but_cannot_confirm_attack():
    from src.gnet9.arbitrator import build_trigger_card
    reference = {"by_level": {"L2": [
        {"scope": "node", "node_id": f"r{i}", "tensor_name": "state", "level": "L2",
         "metrics": {"cpu_load_percent": 20.}, "units": {"cpu_load_percent": "percent"}}
        for i in range(100)]}}
    current = deepcopy(reference)
    current["by_level"]["L2"][0]["metrics"]["cpu_load_percent"] = 9999.
    distance = state_tensor_hausdorff_view(reference, current, time_index=1)
    assert distance["normalized_distance"] == 1.
    assert distance["witnesses"]["current_to_t0_tensor_id"] == "node:r0:state"
    card = build_trigger_card(hausdorff=1., risk=0., lyapunov_pressure=0., decision_pressure=1.,
                              confirmed=False, attack_kind="unknown", source_confirmed=False)
    assert card["response_stage"] == "confirm_observation"
    assert not card["controls"]
