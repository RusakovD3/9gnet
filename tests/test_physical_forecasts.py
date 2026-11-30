import numpy as np
import pytest

from src.gnet9.koopman import (KoopmanOnlineAnalyzer, _ideal_training_vectors,
                               _scale_vector, apply_koopman_to_arbitrator)
from src.gnet9.topology_builder import GNetBaselineBuilder


MODEL = GNetBaselineBuilder().build()


@pytest.mark.parametrize("signals,expected", [
    ({"syn_backlog_growth_ratio": .9}, "syn_flood"),
    ({"distinct_probed_services_count": 1}, "unknown_degradation_or_attack"),
])
def test_active_class_and_advice_follow_sensor_after_changing_hidden_event(signals, expected):
    baseline = {"metric_names": ["OBS.legitimate_loss_ratio"], "vector": [0.]}
    results = []
    for hidden in ("power_attack", "dos"):
        analyzer = KoopmanOnlineAnalyzer.from_t0(MODEL, baseline, step_seconds=2)
        observation = {"active": hidden == "power_attack",
                       "events": [{"kind": hidden, "target_id": "C1", "attack_id": "hidden-" + hidden}],
                       "signature_observations": [{"sensor_node_id": "C2", "signals": signals}]}
        onset = analyzer.analyze_step(MODEL, baseline, attack_state=observation, step_index=1, time_seconds=2)
        assert onset["incident_forecast"]["status"] == "pending"
        result = analyzer.analyze_step(MODEL, baseline, attack_state=observation, step_index=2, time_seconds=4)
        snapshot = {"arbitrator": {}, "attacks": observation}
        apply_koopman_to_arbitrator(snapshot, result)
        assert snapshot["arbitrator"]["trigger_card"]["confirmed"]
        incident = result["incident_forecast"]
        assert incident["status"] == "issued" and incident["target_ids"] == ["C2"]
        assert result["current_attack_kind"] == expected
        assert incident["horizons"][-1]["horizon_seconds"] == 20
        results.append((result, snapshot["arbitrator"]["recommendation"]))
    assert results[0] == results[1]


def test_healthy_training_samples_respect_physical_bounds_and_absence_of_threat():
    names = ["L7.gold_threat_minimum_distance_ms.mean", "L7.koopman_residual.mean",
             "L7.remap_pressure.mean", "L2.cpu_load_percent.max", "L1.sla_margin.min"]
    baseline = np.array([0., 0., 0., 100., 1.])
    rows = _ideal_training_vectors(names, baseline, _scale_vector(names, baseline))
    assert rows.shape == (64, 5)
    assert np.all(rows[:, 0] == 0.)
    assert np.all(rows >= 0.)
    assert np.all(rows[:, 2:] <= [1., 100., 1.])
    assert rows[0] == pytest.approx(baseline)


def test_legacy_event_uses_its_sensor_reading_without_its_scenario_class():
    state = {"metric_names": ["OBS.legitimate_loss_ratio"], "vector": [0.]}
    event = {"target_id": "C1", "kind": "power_attack", "attack_id": "hidden",
             "sensor_signals": {"syn_backlog_growth_ratio": .9}}
    analyzer = KoopmanOnlineAnalyzer.from_t0(MODEL, state, step_seconds=2)
    analyzer.analyze_step(MODEL, state, attack_state={"events": [event]}, step_index=1, time_seconds=2)
    result = analyzer.analyze_step(MODEL, state, attack_state={}, step_index=2, time_seconds=4)
    assert result["current_attack_kind"] == "syn_flood"
    assert result["incident_forecast"]["target_ids"] == ["C1"]
    assert "attack_id" not in result["incident_forecast"]["interpretation"]["classifications"][0]


@pytest.mark.parametrize("legacy", [False, True])
def test_event_without_any_measurements_cannot_confirm_or_classify_an_attack(legacy):
    state = {"metric_names": ["OBS.legitimate_loss_ratio"], "vector": [0.]}
    empty_sensors = {} if legacy else {"signature_observations": [], "target_observations": []}
    outputs = []
    for events in ([], [{"kind": "dos", "target_id": "C1", "attack_id": "simulated"}]):
        analyzer = KoopmanOnlineAnalyzer.from_t0(MODEL, state, step_seconds=2)
        analyzer.analyze_step(MODEL, state, attack_state=empty_sensors, step_index=0, time_seconds=0)
        observation = {**empty_sensors, "active": bool(events), "events": events}
        result = analyzer.analyze_step(MODEL, state, attack_state=observation, step_index=1, time_seconds=2)
        snapshot = {"arbitrator": {}, "attacks": observation}
        apply_koopman_to_arbitrator(snapshot, result)
        assert result["risk_state"] == "nominal"
        assert result["current_attack_kind"] == "none"
        assert not snapshot["arbitrator"]["trigger_card"]["confirmed"]
        assert not snapshot["arbitrator"]["recommendation"]["requires_human_action"]
        assert result["nominal_training"]["transition_accepted"] is True
        outputs.append((result, snapshot["arbitrator"]))
    assert outputs[0] == outputs[1]


def test_novel_loss_does_not_drive_cpu_or_line_outside_observations():
    names = ["L2.cpu_load_percent.max", "EDGE.utilization.mean", "EDGE.loss_probability.max",
             "OBS.gold_sla_compliance_ratio"]
    baseline = {"metric_names": names, "vector": [18., .015, .0015, 1.]}
    analyzer = KoopmanOnlineAnalyzer.from_t0(MODEL, baseline, step_seconds=2)
    analyzer.analyze_step(MODEL, baseline, attack_state={}, step_index=0, time_seconds=0)
    state = {"metric_names": names, "vector": [18., 1.25, .579, .6875]}
    analysis = analyzer.analyze_step(MODEL, state, attack_state={}, step_index=1, time_seconds=2)
    assert analysis["incident_forecast"]["horizons"] == []
    assert analysis["predicted_next_vector"]["vector"] == []
    domains = analysis["training_reference"]["physical_domains"]
    assert domains[names[1]] == {"lower": 0., "upper": None}
    assert domains[names[0]]["upper"] == 100.
    assert domains[names[-1]]["upper"] == 1.


def test_identifiability_reports_observed_inputs_separately_from_prior():
    names = ["L2.cpu_load_percent.max", "OBS.legitimate_loss_ratio"]
    state = {"metric_names": names, "vector": [18., 0.]}
    analyzer = KoopmanOnlineAnalyzer.from_t0(MODEL, state, step_seconds=2)
    spectrum = None
    for step in range(6):
        analysis = analyzer.analyze_step(MODEL, {"metric_names": names, "vector": [18.1, 0.]},
                                         attack_state={}, step_index=step, time_seconds=2 * step)
        spectrum = analysis["nominal_training"]["observed_input_spectrum"]
        assert spectrum["sample_count"] == max(0, step - 1)
    assert spectrum["rank"] == 1
    assert spectrum["singular_values"][1] == 0.
    assert analysis["training_reference"]["synthetic_input_spectrum"]["sample_count"] == 63
    assert np.all(np.isfinite(analysis["nominal_training"]["diagonal_coefficients_used"]))


def test_future_schedule_and_scenario_label_cannot_change_any_issued_horizon():
    baseline = {"metric_names": ["OBS.legitimate_loss_ratio", "L2.cpu_load_percent.max"],
                "vector": [0., 18.]}
    measurement = {**baseline, "vector": [.9, 18.]}
    traces = []
    for scenario, onset in (("mitre-demo", 4), ("predictive-demo", 44)):
        model = KoopmanOnlineAnalyzer.from_t0(MODEL, baseline, step_seconds=2)
        observation = {
            "scenario": scenario,
            "future_attack_start_step": onset,
            "signature_observations": [{"sensor_node_id": "C2", "signals": {"syn_backlog_growth_ratio": .9},
                                        "attack_id": str(onset), "start_step": onset}],
        }
        traces.append([model.analyze_step(MODEL, measurement, attack_state=observation,
                                          step_index=step, time_seconds=2 * step) for step in range(2)])
    for first, second in zip(*traces):
        assert first["incident_forecast"] == second["incident_forecast"]
    assert [row["incident_forecast"]["status"] for row in traces[0]] == ["pending", "issued"]
    assert traces[0][1]["incident_forecast"]["horizons"]


def test_measured_lyapunov_delta_includes_residual_on_same_operator():
    baseline = {"metric_names": ["OBS.legitimate_loss_ratio"], "vector": [0.]}
    model = KoopmanOnlineAnalyzer.from_t0(MODEL, baseline, step_seconds=2)
    # Масштаб потерь 0,40. Нормированные отклонения равны 0,4 и 0,2.
    for step, value in enumerate((.16, .08)):
        analysis = model.analyze_step(MODEL, {**baseline, "vector": [value]},
                                      attack_state={}, step_index=step, time_seconds=2 * step)
    terms = analysis["lyapunov_transition"]
    p = 1. / (1. - .85**2)
    assert terms["observed_delta_raw"] == pytest.approx(-.12 * p)
    assert terms["unforced_delta_raw"] == pytest.approx(-.16)
    assert terms["cross_term_raw"] == pytest.approx(2 * .34 * p * (-.14))
    assert terms["residual_energy_raw"] == pytest.approx(.14**2 * p)


@pytest.mark.parametrize("changed_names,values", [
    (["EDGE.utilization.mean", "L2.cpu_load_percent.max"], [.02, 18.]),
    (["L2.cpu_load_percent.max", "EDGE.utilization.mean"], [float("nan"), .02]),
])
def test_damaged_measurement_is_rejected_before_mutating_forecast_history(changed_names, values):
    state = {"metric_names": ["L2.cpu_load_percent.max", "EDGE.utilization.mean"], "vector": [18., .02]}
    analyzer = KoopmanOnlineAnalyzer.from_t0(MODEL, state, step_seconds=2)
    observed = {"events": [{"kind": "dos", "target_id": "C1"}]}
    with pytest.raises(ValueError):
        analyzer.analyze_step(MODEL, {"metric_names": changed_names, "vector": values},
                              attack_state=observed, step_index=1, time_seconds=2)
    assert analyzer.analysis_revision == 0 and analyzer.previous_vector is None
