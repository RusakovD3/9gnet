"""Панель связывает наблюдения, не создавая решений или знания будущего."""

from copy import deepcopy

import pytest

from src.gnet9.security_dashboard import build_security_dashboard


def test_panel_text_and_status_colors_remain_readable_on_white():
    import matplotlib.pyplot as plt
    from matplotlib.colors import to_rgb
    from src.gnet9.security_panel import SecurityPanel
    from src.gnet9.security_dashboard import ATTACK_COLORS, LEVEL_COLORS

    def luminance(color):
        components = [v / 12.92 if v <= .04045 else ((v + .055) / 1.055) ** 2.4 for v in to_rgb(color)]
        return sum(a * b for a, b in zip(components, (.2126, .7152, .0722)))

    fig = plt.figure()
    try:
        panel = SecurityPanel(fig, [snapshot(0), snapshot(2, events=[event()], stage="emergency")], lambda: None)
        for index in (0, 1):
            panel.update(index)
            for axis in panel.axes.values():
                assert all(luminance(patch.get_facecolor()) > .80 for patch in axis.patches)
                assert all(luminance(t.get_color()) < .185 for t in axis.texts)
        assert all(luminance(c) < .185 for c in (*ATTACK_COLORS.values(), *LEVEL_COLORS.values()))
    finally:
        plt.close(fig)


def snapshot(time, *, events=(), stage="observe", observations=()):
    return {
        "time_seconds": time, "step_index": time // 2,
        "attacks": {"events": list(events),
                    "target_observations": list(observations)},
        "koopman": {},
        "arbitrator": {"recommendation": {
            "response_stage": stage, "execution_mode": "human_only",
            "requires_human_action": stage in {"prepare", "protect", "emergency"},
            "steps_ru": ["Проверьте журнал до решения об ограничении доступа."]}},
    }


def event(kind="dos", target="C1", event_id="A1", **extra):
    return {"attack_id": event_id, "kind": kind, "target_id": target,
            "ingress_nodes": ["RAN_A1"], "routes": [["RAN_A1", "A1", target]],
            "effective_offered_rate_mbps": 100, "effective_packet_rate_pps": 1000, **extra}


def test_nominal_has_no_alarms_and_preserves_saved_recommendation():
    snapshots = [snapshot(0)]
    before = deepcopy(snapshots)
    panel = build_security_dashboard(snapshots, 0)
    assert panel["alarms"] == []
    assert sum(panel["severity_counts"].values()) == 0
    assert panel["severity"] == "info"
    assert not panel["recommendation"]["requires_human_action"]
    panel["recommendation"]["steps_ru"].append("Изменение текста в панели")
    assert snapshots == before


@pytest.mark.parametrize(("stage", "level"), [
    ("observe", "info"), ("confirm_observation", "watch"),
    ("prepare", "warning"), ("protect", "high"), ("emergency", "critical"),
])
def test_severity_reads_saved_stage_not_risk_threshold(stage, level):
    current = snapshot(4, events=[event()], stage=stage)
    current["koopman"]["forecast_risk_score"] = 0.99 if stage == "observe" else 0.0
    panel = build_security_dashboard([current], 0)
    assert panel["severity"] == level
    assert panel["severity_counts"][level] == 1
    assert panel["alarms"][0]["severity"] == level
    assert panel["alarms"][0]["severity_scope"] == "network"
    current["arbitrator"]["trigger_card"] = {"response_stage": stage}
    del current["arbitrator"]["recommendation"]["response_stage"]
    assert build_security_dashboard([current], 0)["severity"] == level


def test_overlapping_types_have_distinct_colors_and_only_global_urgency():
    current = snapshot(4, events=[event(), event("dns_flood", "SRV_DATA", "A2"),
                                  event("brute_force", "C2", "A3")], stage="emergency")
    panel = build_security_dashboard([current], 0)
    assert len(panel["alarms"]) == 3
    assert len({alarm["color"] for alarm in panel["alarms"]}) == 3
    assert panel["severity_counts"]["critical"] == 3
    assert {alarm["severity_scope"] for alarm in panel["alarms"]} == {"network"}


def test_reflected_ddos_distinguishes_query_initiators_from_response_ingress():
    current = snapshot(2, events=[event("ddos", ingress_nodes=["M1_01"],
        routes=[["C5", "C6", "C1"]], external_response_ingress_nodes=["C5"],
        external_segment_modeled=False)])
    alarm = build_security_dashboard([current], 0)["alarms"][0]
    assert alarm["source_ids"] == ["C5"]
    assert alarm["routes"][0][0] == "C5"
    assert any("M1_01" in line for line in alarm["evidence_lines"])
    assert any("Внешний участок" in line for line in alarm["evidence_lines"])


@pytest.mark.parametrize("routes", [[], [["C5", "C2", "C1"]]])
def test_external_scenario_card_labels_peer_and_operator_ingress(routes):
    current = snapshot(2, events=[event("syn_flood", ingress_nodes=["C5"], routes=routes,
        scenario_origin="external", scenario_source_id="EXT_PEER", external_segment_modeled=False)])
    alarm, = build_security_dashboard([current], 0)["alarms"]
    assert alarm["source_ids"] == ["EXT_PEER"]
    assert alarm["routes"] == routes
    assert any("C5" in line and "вход" in line.lower() for line in alarm["evidence_lines"])


def test_past_impact_is_not_presented_as_current_after_availability_returns():
    snapshots = [snapshot(2, events=[event()], observations=[
        {"target_id": "C1", "service_availability_ratio": .5}]),
        snapshot(4, events=[event()], observations=[
        {"target_id": "C1", "service_availability_ratio": 1.0}])]
    assert build_security_dashboard(snapshots, 1)["alarms"][0]["chain"][2]["status"] == "observed"


def test_classic_chain_does_not_invent_exploitation_or_successful_login():
    current = snapshot(2, events=[event("brute_force", effective_failed_authentication_attempt_count=10)],
                       observations=[{"target_id": "C1", "service_availability_ratio": 1.0}])
    alarm = build_security_dashboard([current], 0)["alarms"][0]
    assert all(stage["status"] == "unknown" for stage in alarm["classic_chain"])
    assert any("Успешный вход" in line for line in alarm["evidence_lines"])
    current = snapshot(2, events=[event()], observations=[
        {"target_id": "C1", "service_availability_ratio": 0.8}])
    chain = build_security_dashboard([current], 0)["alarms"][0]["classic_chain"]
    assert {stage["key"] for stage in chain if stage["status"] == "observed"} == {"delivery", "objective"}


def test_exfiltration_retains_observation_time_and_candidate_without_claiming_success():
    current = snapshot(4, events=[event(
        "exfiltration", target="F1_01", mitre_technique_id="T1041",
        sensor_signals={"unusual_egress_bytes_per_second": 50_000},
        routes=[], effective_packet_rate_pps=0, effective_offered_rate_mbps=0,
    )])
    current["koopman"]["signature_entity_records"] = [{
        "target_id": "F1_01", "kind": "exfiltration", "mitre_technique_candidates": ["T1041"],
        "feature_match": {"margin_ratio": 1.1},
    }]
    alarm = build_security_dashboard([snapshot(2), current, snapshot(6)], 2)["alarms"][0]
    assert alarm["mitre_technique_ids"] == alarm["mitre_technique_candidates"] == ["T1041"]
    assert alarm["mitre_tactic_ids"] == ["TA0010"]
    assert alarm["observation_history"] == [{"phase": "active", "time_seconds": 4}]
    assert alarm["classic_chain"][-1]["status"] == "unknown"
    assert any("50000 байт/с" in line for line in alarm["evidence_lines"])


@pytest.mark.parametrize("kind", ["power_attack", "brute_force"])
def test_non_packet_events_do_not_create_flood_paths(kind):
    # Общий конструктор событий сохраняет routes и для управляющих сигналов,
    # но пакетная модель не выпускает по ним атакующие пакеты этих двух типов.
    current = snapshot(2, events=[event(kind)])
    alarm = build_security_dashboard([current], 0)["alarms"][0]
    assert alarm["source_ids"] == ["RAN_A1"]
    assert alarm["routes"] == []
    assert alarm["classic_chain"][2]["status"] == "unknown"
    assert not any("Мбит/с" in line or "пак./с" in line for line in alarm["evidence_lines"])


def test_power_recovery_and_absent_signal_do_not_mean_resolved():
    attack = event("power_attack", event_id="P1", routes=[], effective_offered_rate_mbps=0,
                   effective_packet_rate_pps=0)
    snapshots = [snapshot(2, events=[attack]),
                 snapshot(4, events=[dict(attack, is_recovery_effect=True, power_runtime={
                     "service_availability_ratio": 0.25, "input_voltage_ratio": 1.0})]),
                 snapshot(6)]
    recovery = build_security_dashboard(snapshots, 1)["alarms"][0]
    assert recovery["phase"] == "recovery" and recovery["routes"] == []
    assert recovery["chain"][1]["status"] == "observed"
    assert recovery["chain"][3]["status"] == "unknown"
    history = build_security_dashboard(snapshots, 2)
    assert history["history_count"] == 1 and sum(history["severity_counts"].values()) == 0
    alarm = history["alarms"][0]
    assert alarm["phase"] == "history" and alarm["last_seen_seconds"] == 4
    assert any("устранение причины не подтверждено" in line for line in alarm["evidence_lines"])


def test_voltage_sag_is_not_outage_and_shared_sla_is_not_individual_damage():
    current = snapshot(2, events=[event("power_attack", routes=[])], observations=[{
        "target_id": "C1", "ups_input_voltage_ratio": 0.5, "service_availability_ratio": 1.0}])
    current["attacks"]["sla_restoration"] = {"tiers": [
        {"sla_grade": "gold", "flow_count": 10, "sla_compliant_flow_count": 0}]}
    alarm = build_security_dashboard([current], 0)["alarms"][0]
    assert alarm["chain"][2]["status"] == "unknown"
    assert alarm["classic_chain"][-1]["status"] == "unknown"
    assert not any("SLA" in line for line in alarm["evidence_lines"])


def test_incident_panel_shows_detection_then_only_issued_hypotheses_and_their_level():
    samples = [snapshot(t, events=[event("power_attack", target="SECRET", mitre_technique_id="T1529")])
               for t in (2, 4, 6, 8)]
    for step, sample in enumerate(samples):
        sample["incident_forecast"] = {
            "status": ("monitoring", "pending", "issued", "active")[step],
            "target_ids": [] if step == 0 else ["C1"],
            "detected_step": 2 if step in (1, 2) else None,
            "pending_target_ids": ["C1"] if step == 1 else [],
        }
    samples[2]["incident_forecast"]["interpretation"] = {
        "classifications": [{"target_id": "C1", "kind": "syn_flood", "technique_id": "T1499.001",
                             "level": "L2", "mitre_technique_candidates": ["T1499.001"],
                             "technique_probabilities": {"T1499.001": 0.75, "unknown": 0.25},
                             "queue_evidence": {"mean_queue_packets": 8.0}}],
        "kill_chain": [{"stage": "actions_on_objectives", "label_ru": "Цель", "status": "hypothesis",
                        "level": "L2", "target_id": "C1", "technique_id": "T1499.001"}],
    }
    assert build_security_dashboard(samples, 0)["alarms"] == []
    pending, = build_security_dashboard(samples, 1)["alarms"]
    assert pending["target_id"] == "C1" and pending["mitre_technique_candidates"] == []
    for index in (2, 3):
        alarm, = build_security_dashboard(samples, index)["alarms"]
        assert alarm["mitre_technique_ids"] == [] and alarm["mitre_technique_candidates"] == ["T1499.001"]
        assert alarm["first_seen_seconds"] == 4 and alarm["last_seen_seconds"] == samples[index]["time_seconds"]
        assert "L2" in " ".join(alarm["evidence_lines"])
        assert any(stage["status"] == "hypothesis" and stage["level"] == "L2"
                   for stage in alarm["classic_chain"])


@pytest.mark.parametrize("index", [-1, 1])
def test_invalid_snapshot_index_is_rejected(index):
    with pytest.raises(ValueError):
        build_security_dashboard([snapshot(0)], index)


def test_parallel_cases_on_one_target_keep_their_own_history_chain_and_advice():
    cases = [{"incident_id": f"OBS-1-{i}", "target_ids": ["C1"]} for i in (1, 2)]
    first, second = [case["incident_id"] for case in cases]
    samples = [snapshot(t) for t in (2, 4, 6)]
    for step, sample in enumerate(samples, 1):
        sample["step_index"] = step
        sample["incident_forecast"] = {
            "status": ("pending", "issued", "active")[step - 1],
            "active_case_ids": [first, second] if step == 1 else [second],
            "pending_cases": cases if step == 1 else [], "cases": [],
        }
    for case, kind, technique in zip(cases, ("brute_force", "syn_flood"), ("T1110", "T1499.001")):
        reading = {"target_id": "C1", "kind": kind, "technique_id": technique,
                   "technique_probabilities": {technique: .7}, "mitre_technique_candidates": [technique]}
        samples[1]["incident_forecast"]["cases"].append({
            **case, "issued_step": 2, "recommendation": {"steps_ru": [kind]},
            "interpretation": {"classifications": [reading],
                "kill_chain": [{"stage": "delivery", "status": "hypothesis", "technique_id": technique,
                                "label_ru": kind, "target_id": "C1"}]},
        })
    for index in (1, 2):
        result = {a["incident_id"]: a for a in build_security_dashboard(samples, index)["alarms"]}
        assert set(result) == {first, second}
        assert result[first]["phase"] == "history" and result[first]["last_seen_seconds"] == 2
        assert result[second]["phase"] == "active" and result[second]["last_seen_seconds"] == samples[index]["time_seconds"]
        for alarm in result.values():
            assert alarm["first_seen_seconds"] == 2
            assert alarm["recommendation"]["steps_ru"] == [alarm["kind"]]
            assert [stage["label"] for stage in alarm["classic_chain"]] == [alarm["kind"]]
