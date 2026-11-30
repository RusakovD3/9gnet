import pytest

from src.gnet9 import arbitrator
from src.gnet9.topology_builder import GNetBaselineBuilder


MODEL = GNetBaselineBuilder().build()


def sample(observations, queue, *, compact=False):
    from src.gnet9.incident_analysis import capture_incident_evidence, interpret_incident

    metrics = {"mean_queue_packets": queue, "mean_delay_ms": 5.0, "utilization_ratio": 0.75}
    runtime = ({"node_ids": ["C1"], "vertex_metric_names": list(metrics),
                "vertex_vectors": [list(metrics.values())]} if compact else
               {"nodes": [{"id": "C1", "metrics": metrics, "attack_profile_name": "power_attack"}]})
    evidence = capture_incident_evidence(observations, runtime, MODEL, step_index=6)
    return interpret_incident(evidence, step_seconds=2, spectral_radius=0.8)


def test_queue_modulates_only_supported_techniques_and_full_equals_compact():
    raw = [{"sensor_node_id": "C1", "signals": {"syn_backlog_growth_ratio": 0.90}}]
    idle = sample(raw, 0.0)["classifications"][0]
    busy = sample(raw, 1.0)
    assert busy == sample(raw, 1.0, compact=True)
    row, = busy["classifications"]
    assert row["technique_id"] == "T1499.001"
    assert row["level"] == "L2" and row["queue_evidence"]["mean_queue_packets"] == 1.0
    assert row["technique_probabilities"]["T1499.001"] > idle["technique_probabilities"]["T1499.001"]
    assert sum(row["technique_probabilities"].values()) == pytest.approx(1)
    assert busy["probability_is_calibrated"] is False
    assert all(stage["status"] == "unknown" for stage in busy["kill_chain"]
               if stage["stage"] in {"installation", "weaponization"})
    assert any(stage["level"] == "L2" and stage["step_index"] == 6
               for stage in busy["kill_chain"] if stage["status"] == "hypothesis")


def test_same_node_observations_stay_separate_and_labels_cannot_name_technique():
    raw = [{"sensor_node_id": "C1", "signals": {"user_launched_process_count": 2}},
           {"sensor_node_id": "C1", "signals": {"endpoint_cpu_rise_ratio": 0.80},
            "kind": "user_execution", "mitre_technique_id": "T1204"}]
    result = sample(raw, 100)
    assert len(result["classifications"]) == 2
    assert all(row["technique_probabilities"] == {"unknown": 1.0} and row["technique_id"] is None
               for row in result["classifications"])


def test_specific_queue_signature_can_distinguish_syn_from_generic_packet_pressure():
    raw = [{"sensor_node_id": "C1", "signals": {
        "traffic_acceleration_ratio": 0.70, "target_concentration_ratio": 0.90,
        "observed_packet_rate_pps": 12000, "observed_ingress_count": 3, "syn_backlog_growth_ratio": 0.88,
    }}]
    row, = sample(raw, 1.0)["classifications"]
    assert row["technique_id"] == "T1499.001" and row["attack_family"] == "ddos"
    assert row["attack_mechanism"] == "syn_flood"
    assert row["technique_probabilities"]["T1498.001"] < row["technique_probabilities"]["T1499.001"]


def test_issue_uses_new_measurement_and_previous_mask_lag_without_merging_channels():
    from src.gnet9.incident_analysis import capture_incident_evidence, interpret_incident, refresh_incident_evidence

    def obs(target, count):
        return {"sensor_node_id": target, "signals": {"distinct_probed_services_count": count}}

    old = capture_incident_evidence([obs("C1", 3), obs("C2", 4)], {}, MODEL, step_index=7)
    current = refresh_incident_evidence(old, [obs("C1", 12), obs("C2", 7), obs("C2", 9), obs("C3", 12)],
                                        {}, MODEL, step_index=8)
    c1, c2 = interpret_incident(current, step_seconds=2, spectral_radius=1)["classifications"]
    assert (c1["target_id"], c1["step_index"], c1["technique_id"]) == ("C1", 8, "T1046")
    assert 0.6 < c1["sensor_mask_scores"]["T1046"] < 0.8
    assert c2["step_index"] == 7 and c2["signals"] == {"distinct_probed_services_count": 4}
    assert old[0]["signals"] == {"distinct_probed_services_count": 3}


def test_game_charges_capex_once_opex_by_horizon_and_reports_minimax_loss():
    args = dict(target_ids=["C1"], threat_pressure=1.0, matrix_koopman_pressure=0)
    short = arbitrator.evaluate_defense_game(MODEL, **args, horizon_seconds=20)
    long = arbitrator.evaluate_defense_game(MODEL, **args, horizon_seconds=200)
    a = short["economics"]["costs_by_action"]["RECOMMEND_REVIEW"]
    b = long["economics"]["costs_by_action"]["RECOMMEND_REVIEW"]
    assert a["capex_points"] == b["capex_points"] > 0
    assert b["opex_points"] == pytest.approx(10 * a["opex_points"])
    assert a["total_cost_points"] == pytest.approx(a["capex_points"] + a["opex_points"])
    assert short["recommended_action"] != long["recommended_action"]
    assert short["minimax_loss"]["action"] == short["recommended_action"]
    assert short["minimax_loss"]["value"] == pytest.approx(1.0 - short["selected"]["defender_payoff"])
    assert short["pure_nash_equilibria"] and long["pure_nash_equilibria"]


def test_change_to_scenario_annotations_does_not_change_measurement_vector_or_pressure():
    measured = {"maximum_target_utilization_percent": 30.0, "legitimate_loss_ratio": 0.05}
    annotated = {**measured, "active_count": 123, "maximum_intensity_ratio": 1.0,
                 "impacted_gold_flow_count": 48, "attack_rate_mbps": 5000.0,
                 "target_resource_pressure": 0.99}
    assert arbitrator.build_state_vector({}, observation={"attacks": measured}) == (
        arbitrator.build_state_vector({}, observation={"attacks": annotated}))
    assert arbitrator._attack_signals({"attacks": annotated})["attack_pressure"] == pytest.approx(0.30)
