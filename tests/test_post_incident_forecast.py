"""Порядок выпуска и известная траектория инцидента."""

from copy import deepcopy

import pytest

from src.gnet9.koopman import KoopmanOnlineAnalyzer
from src.gnet9.incident_forecast import geometric_alarm, measured_signatures
from src.gnet9.dynamics import DynamicsConfig, simulate_stationary_dynamics
from src.gnet9.topology_builder import GNetBaselineBuilder


def test_observation_then_single_forecast_then_reset_with_new_episode():
    model = GNetBaselineBuilder().build()
    metric = "OBS.legitimate_loss_ratio"
    state = {"metric_names": [metric], "vector": [0.]}
    analyzer = KoopmanOnlineAnalyzer.from_t0(model, state, step_seconds=3)
    evidence = {"sensor_node_id": "C1", "signals": {"distinct_probed_services_count": 8}}
    event = {"signature_observations": [evidence]}
    original = deepcopy(event)

    def observe(step, loss, observation):
        return analyzer.analyze_step(model, {**state, "vector": [loss]},
                                     attack_state=observation, step_index=step,
                                     time_seconds=step * 3)["incident_forecast"]

    for step in (0, 1):
        dormant = observe(step, 0., {"future_attack_step": 2, "target_id": "C1",
                                     "signature_observations": [{"sensor_node_id": "C1",
                                                                 "signals": {"interval_seconds": 3}}]})
        assert dormant["status"] == "monitoring" and not dormant["horizons"]
    pending = observe(2, .2, event)
    assert pending["status"] == "pending" and not pending["horizons"]
    issued = observe(3, .3, event)
    assert (issued["detected_step"], issued["issued_step"]) == (2, 3)
    assert issued["status"] == "issued" and issued["target_ids"] == ["C1"]
    assert [row["target_time_seconds"] for row in issued["horizons"]] == [12, 15, 18, 21, 24, 27]
    # K=.85, последний возмущающий импульс u=.3-.85*.2=.13.
    # На следующем интервале неизвестный новый импульс принимается за 0.
    first, second = issued["horizons"][:2]
    assert first["metrics"][metric] == pytest.approx(.385)
    assert second["metrics"][metric] == pytest.approx(.32725)
    assert second["sustained_metrics"][metric] == pytest.approx(.45725)
    assert first["unforced_metrics"][metric] == pytest.approx(.255)
    assert issued["lyapunov_stability_factor"] == pytest.approx(.85 ** 2)
    assert issued["spectrum"]["spectral_radius"] == pytest.approx(.85)
    assert observe(4, .4, event)["status"] == "active"
    assert observe(5, 0., {})["status"] == "monitoring"
    assert observe(6, .1, event)["status"] == "pending"
    # Короткий однокадровый сигнал также даёт прогноз на следующем шаге.
    recovered = observe(7, 0., {"events": [{"kind": "hidden", "target_id": "other"}]})
    assert (recovered["status"], recovered["detected_step"], recovered["target_ids"]) == ("issued", 6, ["C1"])
    assert recovered["horizons"][0]["metrics"][metric] == 0.
    assert event == original


def test_legacy_sensor_samples_and_empty_modern_channel():
    hidden = {"kind": "irrelevant", "attack_id": "secret", "start_step": 999}
    legacy = {"events": [{**hidden, "target_id": "router", "sensor_signals": {
        "authentication_failure_ratio": .9, "future_intensity": 4.}}]}
    assert measured_signatures(legacy) == [{"sensor_node_id": "router",
                                            "signals": {"authentication_failure_ratio": .9}}]
    assert measured_signatures({**legacy, "signature_observations": []}) == []


def test_local_geometry_can_detect_an_affected_link_without_signature():
    def block(distance, entity, innovation):
        return {"hausdorff_mahalanobis_to_t0": distance,
                "top_deformed_entities": [{"entity_id": entity, "innovation_chi_square": innovation}]}
    local = {"innovation_chi_square_threshold": 24.7,
             "vertices": block(0., "untouched", 0.), "edges": block(5., ("a", "b"), 25.)}
    assert geometric_alarm(local, degraded=True) == ["a", "b"]
    assert geometric_alarm(local, degraded=False) == []


def test_changed_positive_channels_on_one_sensor_trigger_separate_forecasts():
    model = GNetBaselineBuilder().build()
    state = {"metric_names": ["OBS.legitimate_loss_ratio"], "vector": [0.]}
    analyzer = KoopmanOnlineAnalyzer.from_t0(model, state, step_seconds=5)

    def step(i, auth, syn):
        signals = {"authentication_failure_ratio": auth, "syn_backlog_growth_ratio": syn}
        return analyzer.analyze_step(model, state, attack_state={"signature_observations": [
            {"sensor_node_id": "C1", "signals": signals}]}, step_index=i, time_seconds=5*i)["incident_forecast"]

    assert step(1, 1., 0.)["status"] == "pending"
    first = step(2, 0., .7)
    assert first["detected_step"] == 1 and first["pending_target_ids"] == ["C1"]
    assert first["forcing_assumption"] == "unforced_recovery"
    second = step(3, 0., .8)
    assert second["detected_step"] == 2 and not second["pending_target_ids"]
    assert second["forcing_assumption"] == "last_observed_disturbance_one_interval"


def test_runtime_resets_observation_window_only_after_consequence_rollout():
    model = GNetBaselineBuilder().build()
    run = simulate_stationary_dynamics(model, DynamicsConfig(
        attack_scenario="mitre-demo", attack_start_step=2, step_count=3, step_seconds=5,
        snapshot_detail="summary", packet_detail="summary",
    ))
    snapshots = run["snapshots"]
    assert [s["incident_forecast"]["status"] for s in snapshots] == ["monitoring", "monitoring", "pending", "issued"]
    for s in snapshots:
        reasons = s["koopman"]["kalman_filter"]["local_observation"]["window"]["global_reset_reasons"]
        assert reasons == (["post_incident_forecast"] if s["incident_forecast"]["horizons"] else [])
    assert snapshots[0]["koopman"]["ideal_operator_fingerprint"] == snapshots[-1]["koopman"]["ideal_operator_fingerprint"]
    assert not snapshots[-1]["koopman"]["nominal_training"]["transition_accepted"]


def test_nominal_training_changes_forecast_of_line_load_without_changing_damage_axes():
    model = GNetBaselineBuilder().build()
    load = "EDGE.utilization.mean"
    metrics = ["OBS.legitimate_loss_ratio", "OBS.legitimate_delivery_ratio",
               "OBS.gold_sla_compliance_ratio", "OBS.silver_delivery_ratio",
               "OBS.bronze_delivery_ratio", "OBS.maximum_target_utilization_percent", load]
    reference = {"metric_names": metrics, "vector": [0., 1., 1., 1., 1., 0., .1]}
    signal = {"signature_observations": [{"sensor_node_id": "C1", "signals": {"syn_backlog_growth_ratio": .8}}]}

    def project(last_healthy_load):
        analyzer = KoopmanOnlineAnalyzer.from_t0(
            model, reference, step_seconds=5, kalman_process_variance=1., kalman_measurement_variance=.0001,
        )
        for i, observed_load in enumerate((.1, .9, last_healthy_load, .3, 1.2)):
            state = {**reference, "vector": [*reference["vector"][:-1], observed_load]}
            result = analyzer.analyze_step(model, state, attack_state=signal if i >= 3 else {},
                                           step_index=i, time_seconds=5*i)
        return result

    low, high = project(.1), project(.9)
    low_point, high_point = [result["incident_forecast"]["horizons"][0]["metrics"] for result in (low, high)]
    # x_next = x_now + K(x_now - x_previous); обе модели видят 0,3 и 1,2.
    for result, point in ((low, low_point), (high, high_point)):
        coefficient = result["nominal_training"]["diagonal_coefficients_used"][-1]
        assert point[load] == pytest.approx(1.2 + .9 * coefficient)
        assert result["incident_forecast"]["consequence_pressure"] == 0.
    assert high_point[load] > low_point[load] + .8
    assert [high_point[key] for key in metrics[:-1]] == [low_point[key] for key in metrics[:-1]]


def test_offered_load_above_service_capacity_cannot_train_the_healthy_operator():
    model = GNetBaselineBuilder().build()
    state = {"metric_names": ["EDGE.utilization.mean"], "vector": [.3]}
    analyzer = KoopmanOnlineAnalyzer.from_t0(model, state, step_seconds=5)
    for i, load in enumerate((.3, 1.2, .4)):
        result = analyzer.analyze_step(model, {**state, "vector": [load]}, attack_state={},
                                       step_index=i, time_seconds=5*i)
        assert not result["nominal_training"]["transition_accepted"]
        assert result["nominal_training"]["observation_eligible"] == (load <= 1.)


def test_missing_sample_does_not_form_a_training_transition_or_delayed_release():
    model = GNetBaselineBuilder().build()
    state = {"metric_names": ["EDGE.utilization.mean"], "vector": [.3]}
    analyzer = KoopmanOnlineAnalyzer.from_t0(model, state, step_seconds=5)
    def observe(i, sensor):
        return analyzer.analyze_step(model, state, attack_state=sensor, step_index=i, time_seconds=5*i)
    observe(0, {})
    assert not observe(2, {})["nominal_training"]["transition_accepted"]
    detected = observe(3, {"signature_observations": [{"sensor_node_id": "C1",
                                                        "signals": {"syn_backlog_growth_ratio": .8}}]})
    assert detected["incident_forecast"]["status"] == "pending"
    assert observe(5, {})["incident_forecast"]["status"] == "monitoring"
    before = analyzer.analysis_revision
    with pytest.raises(ValueError):
        observe(5, {})
    assert analyzer.analysis_revision == before
