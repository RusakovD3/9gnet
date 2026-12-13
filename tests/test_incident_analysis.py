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


@pytest.mark.parametrize("reverse_rows", [False, True])
def test_overlapping_readings_with_the_same_fields_survive_two_releases_and_resets(reverse_rows):
    from src.gnet9.koopman import KoopmanOnlineAnalyzer
    from src.gnet9.runtime_metrics import EDGE_METRICS, VERTEX_METRICS

    state = {"metric_names": ["OBS.legitimate_loss_ratio"], "vector": [0.]}
    local = {"node_ids": ["C1", "C2"], "vertex_metric_names": list(VERTEX_METRICS),
             "vertex_vectors": [[1.] * len(VERTEX_METRICS)] * 2, "edge_ids": [("C1", "C2")],
             "edge_metric_names": list(EDGE_METRICS), "edge_vectors": [[1.] * len(EDGE_METRICS)]}
    analyzer = KoopmanOnlineAnalyzer.from_t0(MODEL, state, runtime_state=local, step_seconds=2)
    syn = {"sensor_node_id": "C1", "signals": {"syn_backlog_growth_ratio": .9, "dhcp_service_pressure_ratio": .01}}
    dhcp = {"sensor_node_id": "C1", "signals": {"syn_backlog_growth_ratio": .01, "dhcp_service_pressure_ratio": .9}}
    scan = {"sensor_node_id": "C2", "signals": {"distinct_probed_services_count": 12}}

    def observe(step, readings):
        report = analyzer.analyze_step(
            MODEL, state, step_index=step, time_seconds=2 * step, runtime_state=local,
            attack_state={"signature_observations": readings[::-1] if reverse_rows else readings},
        )
        incident = report["incident_forecast"]
        reset = report["kalman_filter"]["local_observation"]["window"]["global_reset_reasons"]
        assert reset == (["post_incident_forecast"] if incident["status"] == "issued" else [])
        return incident

    assert observe(0, [])["status"] == "monitoring"
    assert observe(1, [syn])["status"] == "pending"
    first = observe(2, [syn, dhcp, scan])
    assert first["detected_step"] == 1 and first["issued_step"] == 2
    assert first["pending_target_ids"] == ["C1", "C2"]
    previous, = first["interpretation"]["classifications"]
    assert (previous["target_id"], previous["step_index"], previous["technique_id"]) == ("C1", 2, "T1499.001")

    second = observe(3, [scan, dhcp, syn])
    assert second["detected_step"] == 2 and second["issued_step"] == 3 and second["pending_target_ids"] == []
    classes = second["interpretation"]["classifications"]
    assert [(row["target_id"], row["step_index"], row["kind"]) for row in classes] == [
        ("C1", 3, "dhcp_flood"), ("C2", 3, "network_discovery"),
    ]
    # Неизменившийся отсчёт SYN уже имеет собственный выпуск на шаге 2.
    # На шаге 3 выдаются только два дополнительно обнаруженных эпизода.
    pending_ids = {row["incident_id"] for row in first["pending_cases"]}
    assert pending_ids == {case["incident_id"] for case in second["cases"]}
    assert all(len(case["interpretation"]["classifications"]) == 1 for case in second["cases"])
    assert all("previous_signals" in row for row in classes)
    assert observe(4, [dhcp])["status"] == "active"


def test_duplicate_sensor_delivery_updates_the_existing_observation_without_an_extra_release():
    from src.gnet9.incident_forecast import IncidentMonitor, measured_signatures

    monitor = IncidentMonitor()

    def observe(step, counts):
        readings = [{"sensor_node_id": "C1", "signals": {"distinct_probed_services_count": count},
                     "attack_id": index, "kind": "user_execution"} for index, count in enumerate(counts)]
        return monitor.observe(step=step, time=step * 2, signatures=measured_signatures({"signature_observations": readings}),
                               geometric_targets=[], local=None, runtime_state={}, model=MODEL)

    observe(1, [4])
    report, due = observe(2, [12, 12])
    assert report["pending_target_ids"] == []
    refreshed, = due["evidence"]
    assert refreshed["step_index"] == 2 and refreshed["signals"] == {"distinct_probed_services_count": 12.}
    assert refreshed["previous_signals"] == {"distinct_probed_services_count": 4.}
    assert "attack_id" not in refreshed and "kind" not in refreshed
    assert observe(3, [7])[0]["status"] == "active"


@pytest.mark.parametrize(("probes", "control", "kind", "technique"), [
    (12, .36, "unknown_degradation_or_attack", None),
    (12, .72, "unknown_degradation_or_attack", None),
    (12, .20, "network_discovery", "T1046"),
    (8, .36, "power_attack", "T0831"),
])
def test_independent_power_evidence_survives_the_sensor_signature_ranking(probes, control, kind, technique):
    readings = [{"sensor_node_id": "C1", "signals": {"distinct_probed_services_count": probes,
                                                     "power_control_anomaly_ratio": control,
                                                     "power_control_setpoint_mismatch_count": 1,
                                                     "service_availability_ratio": 1,
                                                     "host_powered_on": 1, "host_boot_in_progress": 0}}]
    row, = sample(readings, .5)["classifications"]
    assert set(row["mitre_technique_candidates"]) == {"T0831", "T1046"}
    assert (row["kind"], row["technique_id"]) == (kind, technique)
    if technique is None:
        assert row["technique_probabilities"]["T1046"] == row["technique_probabilities"]["T0831"]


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


def test_equally_supported_techniques_remain_candidates_and_use_wald():
    signals = {"distinct_probed_services_count": 24, "dhcp_service_pressure_ratio": 1.0}
    result = sample([{"sensor_node_id": "C1", "signals": signals}], queue=0)
    row, = result["classifications"]
    probabilities = row["technique_probabilities"]
    assert probabilities["T1046"] == probabilities["T1499.002"] > probabilities["unknown"]
    assert set(row["mitre_technique_candidates"]) == {"T1046", "T1499.002"}
    assert row["technique_id"] is None
    assert all(item["status"] == "unknown" for item in result["kill_chain"])
    game = arbitrator.evaluate_defense_game(MODEL, target_ids=["C1"], classifications=[row],
                                            threat_pressure=0.5, matrix_koopman_pressure=0.0)
    assert game["selection_mode"] == "wald_maximin_fixed_load_scenarios"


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


@pytest.mark.parametrize(("second", "mode", "reason"), [
    ("T1046", "pure_nash", "recognized_technique"),
    ("T1204", "wald_maximin_fixed_load_scenarios", "mixed_classifications"),
    (None, "wald_maximin_fixed_load_scenarios", "mixed_classifications"),
])
def test_game_uses_the_classifiers_winning_technique_for_each_target(second, mode, reason):
    rows = [{"target_id": "C1", "technique_id": "T1046", "mitre_technique_candidates": ["T1046", "T1204"]},
            {"target_id": "C2", "technique_id": second, "mitre_technique_id": "T1046"}]
    game = arbitrator.evaluate_defense_game(MODEL, target_ids=["C1", "C2"], classifications=rows,
                                            threat_pressure=1., matrix_koopman_pressure=.5)
    assert game["selection_mode"] == mode
    assert game["selection_reason"] == reason and game["selection_reason_ru"]
    assert game["recommended_action"] == game["selected"]["defender_action"]
    assert game["recognized_technique_ids"] == sorted(set(filter(None, ["T1046", second])))


def test_unclassified_targets_and_candidates_do_not_enable_nash():
    args = dict(target_ids=["C1", "C2"], threat_pressure=.5, matrix_koopman_pressure=0.)
    candidate = {"target_id": "C1", "mitre_technique_candidates": ["T1046"], "kind": "network_scan"}
    assert arbitrator.evaluate_defense_game(MODEL, **args, classifications=[candidate])["selection_reason"] == "unknown_technique"
    partial = {**candidate, "technique_id": "T1046"}
    assert arbitrator.evaluate_defense_game(MODEL, **args, classifications=[partial])["selection_reason"] == "mixed_classifications"


def _solve_example(payoffs, *, costs=(0.1, 0.1), technique="T1046", reverse=False, deficits=None):
    cells = [
        {"defender_action": action, "attacker_action": scenario, "defender_payoff": defender, "attacker_payoff": attacker}
        for (action, scenario), (defender, attacker) in zip([("A", "X"), ("A", "Y"), ("B", "X"), ("B", "Y")], payoffs)
    ]
    if deficits is not None:
        for cell, deficit in zip(cells, deficits):
            cell["residual_sla_deficit"] = deficit
    return arbitrator._solve_defense_game(
        cells[::-1] if reverse else cells, dict(zip(("A", "B"), costs)),
        target_ids=["C1"], classifications=[{"target_id": "C1", "technique_id": technique}],
    )


def test_two_equilibria_select_better_defender_payoff_while_wald_guarantee_can_differ():
    payoffs = [(.9, 1), (.1, 0), (.4, 0), (.7, 1)]
    known = _solve_example(payoffs)
    unknown = _solve_example(payoffs, technique=None)
    assert len(known["pure_nash_equilibria"]) == 2
    assert known["selected"] in known["pure_nash_equilibria"]
    assert known["recommended_action"] == "A" and known["selected"]["attacker_action"] == "X"
    assert unknown["recommended_action"] == "B" and unknown["selected"]["attacker_action"] == "X"
    assert known["wald_maximin"] == unknown["wald_maximin"]
    assert known["minimax_loss"] == unknown["minimax_loss"]
    assert known["minimax_loss"]["value"] == pytest.approx(.6)


def test_tied_nash_payoffs_choose_lower_cost_then_stable_action_and_scenario_codes():
    payoffs = [(1, 1)] * 4
    for reverse in (True, False):
        selected = _solve_example(payoffs, costs=(.5, .2), reverse=reverse)["selected"]
        assert (selected["defender_action"], selected["attacker_action"]) == ("B", "X")
        selected = _solve_example(payoffs, reverse=reverse)["selected"]
        assert (selected["defender_action"], selected["attacker_action"]) == ("A", "X")


def test_no_pure_nash_equilibrium_uses_wald_even_for_a_recognized_technique():
    # Matching pennies: defender wins for equal choices, the other player for opposite choices.
    game = _solve_example([(1, 0), (0, 1), (0, 1), (1, 0)])
    assert game["pure_nash_equilibria"] == []
    assert (game["selection_mode"], game["selection_reason"]) == ("wald_maximin_fixed_load_scenarios", "no_pure_equilibrium")
    assert game["recommended_action"] == game["wald_maximin"]["action"]
    assert game["selected"]["defender_payoff"] == 0


@pytest.mark.parametrize(("a", "b"), [
    ({"bronze": 0., "silver": 0., "gold": .02}, {"bronze": 1., "silver": 1., "gold": .01}),
    ({"gold": .2, "silver": .1, "bronze": 0.}, {"gold": .2, "silver": .09, "bronze": 1.}),
    ({"bronze": 0., "silver": .1}, {"bronze": 1., "silver": .09}),
    ({"bronze": .1}, {"bronze": .09}),
])
def test_best_responses_and_wald_respect_available_service_priority_before_payoff(a, b):
    # A приносит больше денег при обоих сценариях. B лучше по первому различающемуся классу.
    payoffs = [(.95, 1), (.9, 0), (.4, 0), (.3, 1)]
    for technique in ("T1046", None):
        game = _solve_example(payoffs, technique=technique, deficits=[a, a, b, b])
        assert game["recommended_action"] == "B"
        assert game["selected"]["attacker_action"] == "Y"
        assert [(cell["defender_action"], cell["attacker_action"]) for cell in game["pure_nash_equilibria"]] == [("B", "Y")]
        assert game["wald_maximin"]["action"] == "B"
        assert game["minimax_loss"]["action"] == "A"
        assert game["minimax_loss"]["value"] == pytest.approx(.1)


def test_nash_prefers_lower_gold_deficit_among_two_equilibria_before_payoff_or_price():
    payoffs = [(.9, 1), (.85, 0), (.3, 0), (.4, 1)]
    deficits = [{"gold": x} for x in (.1, .3, .2, .05)]
    for reverse in (False, True):
        game = _solve_example(payoffs, deficits=deficits, costs=(.01, .6), reverse=reverse)
        assert {(c["defender_action"], c["attacker_action"]) for c in game["pure_nash_equilibria"]} == {
            ("A", "X"), ("B", "Y")}
        assert game["recommended_action"] == "B" and game["selected"]["attacker_action"] == "Y"


def test_wald_uses_one_real_worst_scenario_per_action_and_keeps_economic_minimax_separate():
    payoffs = [(.9, 1), (.1, 0), (.8, 0), (.7, 1)]
    deficits = [dict(gold=.2, silver=0., bronze=0.), dict(gold=.19, silver=1., bronze=1.),
                dict(gold=.2, silver=.1, bronze=0.), dict(gold=.2, silver=.1, bronze=.1)]
    for reverse in (False, True):
        game = _solve_example(payoffs, deficits=deficits, technique=None, reverse=reverse)
        wald = game["wald_maximin"]
        # X опаснее для Gold у A; именно его Silver=0 сравнивается с Silver=.1 у B/Y.
        assert game["recommended_action"] == wald["action"] == "A"
        assert game["selected"] == wald["worst_outcome_by_action"]["A"]
        assert {a: c["attacker_action"] for a, c in wald["worst_outcome_by_action"].items()} == {"A": "X", "B": "Y"}
        assert wald["worst_outcome_by_action"]["A"]["residual_sla_deficit"] == deficits[0]
        assert wald["worst_payoff_by_action"] == {"A": .1, "B": .7}
        assert game["minimax_loss"]["action"] == "B" and game["minimax_loss"]["value"] == pytest.approx(.3)


def test_wald_tied_guarantees_use_stable_scenario_cost_then_action_also_without_sla():
    payoffs = [(.5, 1)] * 4
    for deficits in (None, [{}] * 4, [{"silver": .2}] * 4):
        for reverse in (False, True):
            for costs, expected in (((.2, .1), "B"), ((.2, .2), "A")):
                game = _solve_example(payoffs, deficits=deficits, technique=None, reverse=reverse, costs=costs)
                assert (game["recommended_action"], game["selected"]["attacker_action"]) == (expected, "X")
                assert game["minimax_loss"]["action"] == expected
                assert game["wald_maximin"]["worst_outcome_by_action"][expected] == game["selected"]


def test_distinct_sensors_have_separate_forecasts_games_and_response_steps():
    from src.gnet9.koopman import KoopmanOnlineAnalyzer, apply_koopman_to_arbitrator

    load = "OBS.maximum_target_utilization_percent"
    metrics = [load, "OBS.legitimate_loss_ratio"]
    state = {"metric_names": metrics, "vector": [0., 0.]}
    readings = [
        {"sensor_node_id": "C1", "signals": {"syn_backlog_growth_ratio": .9}},
        {"sensor_node_id": "C2", "signals": {"distinct_probed_services_count": 12}},
    ]
    attacks = {"signature_observations": readings, "target_observations": [
        {"target_id": "C1", "estimated_resource_utilization_percent": 80.},
        {"target_id": "C2", "estimated_resource_utilization_percent": 40.},
    ]}
    def observe(annotation):
        analyzer = KoopmanOnlineAnalyzer.from_t0(MODEL, state, step_seconds=7)
        for i in range(3):
            current = {**attacks, **annotation} if i else {}
            view = analyzer.analyze_step(MODEL, state, attack_state=current,
                                         step_index=i, time_seconds=7*i)
        snapshot = {"arbitrator": {}, "attacks": current}
        apply_koopman_to_arbitrator(snapshot, view, model=MODEL)
        return view["incident_forecast"]["cases"]

    syn, scan = observe({})
    assert observe({"events": [{"attack_id": "OTHER", "start_step": 99}],
                    "next_attack_start": 3}) == [syn, scan]
    assert syn["incident_id"] != scan["incident_id"]
    for case, target, level, kind, technique, term in (
            (syn, "C1", 80., "syn_flood", "T1499.001", "SYN"),
            (scan, "C2", 40., "network_discovery", "T1046", "разным службам")):
        assert case["target_ids"] == case["recommendation"]["target_ids"] == [target]
        assert case["recommendation"]["attack_kind"] == kind
        assert any(term in row for row in case["recommendation"]["steps_ru"])
        assert case["game_theory"]["recognized_technique_ids"] == [technique]
        assert {stage["target_id"] for stage in case["interpretation"]["kill_chain"]
                if stage["status"] == "hypothesis"} == {target}
        assert case["metric_scope"] == {"target": [load], "network": ["OBS.legitimate_loss_ratio"]}
        assert [p["horizon_seconds"] for p in case["horizons"]] == [7, 14, 21]
        assert all(p["metrics"][load] == level for p in case["horizons"])
        assert case["detected_step"] == 1 and case["issued_step"] == 2


def test_indistinguishable_new_reading_keeps_alternative_evidence_without_false_history():
    from src.gnet9.incident_forecast import IncidentMonitor

    monitor = IncidentMonitor()
    def observe(step, counts):
        return monitor.observe(step=step, time=step*2, signatures=[
            {"sensor_node_id": "C1", "signals": {"distinct_probed_services_count": count}}
            for count in counts], geometric_targets=[], local=None, runtime_state={}, model=MODEL)

    observe(1, [4])
    second, first_inputs = observe(2, [5, 6])
    assert second["cases"][0]["ambiguous_observation"]
    assert not first_inputs["continued"] and "previous_signals" not in first_inputs["evidence"][0]
    pending, = second["pending_cases"]
    third, inputs = observe(3, [5, 6])
    issued, = third["cases"]
    assert issued["incident_id"] == pending["incident_id"]
    assert issued["ambiguous_observation"] and not third["pending_cases"]
    assert [r["signals"]["distinct_probed_services_count"] for r in inputs["evidence"]] == [5, 6]
    assert all("previous_signals" not in row for row in inputs["evidence"])


def test_ended_and_continuing_cases_share_one_network_loss_trajectory():
    from src.gnet9.koopman import KoopmanOnlineAnalyzer

    loss = "OBS.legitimate_loss_ratio"
    baseline = {"metric_names": [loss], "vector": [0.]}
    analyzer = KoopmanOnlineAnalyzer.from_t0(MODEL, baseline, step_seconds=2)
    for step, nodes in enumerate(([], ["C1", "C2"], ["C2"])):
        signals = [{"sensor_node_id": node, "signals": {"distinct_probed_services_count": 8}} for node in nodes]
        result = analyzer.analyze_step(MODEL, dict(baseline, vector=[.1 * step]),
                                       attack_state={"signature_observations": signals},
                                       step_index=step, time_seconds=2*step)["incident_forecast"]
    ended, continuing = result["cases"]
    assert ended["forcing_assumption"] == "unforced_recovery"
    assert continuing["forcing_assumption"] == ended["network_forcing_assumption"] == result["forcing_assumption"]
    assert ended["horizons"] == continuing["horizons"] == result["horizons"]
