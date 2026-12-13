import pytest

from src.gnet9.addressing import build_network_identities
from src.gnet9.attack_signatures import match_attack_signature
from src.gnet9.attacks import (
    MITRE_DEMO_ATTACKS,
    MITRE_T1110_001_ATTEMPTS_PER_SECOND,
    active_attack_events,
    apply_attack_effects,
    attack_catalog,
    mitre_tensor_mapping_catalog,
)
from src.gnet9.constants import SUBSCRIBER_COUNT
from src.gnet9.dynamics import DynamicsConfig, simulate_stationary_dynamics
from src.gnet9.packet_simulator import _attack_packet_samples, simulate_packet_snapshot
from src.gnet9.routing import path_uses_only_data_plane_transit
from src.gnet9.topology_builder import GNetBaselineBuilder


MODEL = GNetBaselineBuilder().build()


def test_short_flow_drops_follow_the_expected_rate_and_replay_by_flow():
    def event_at(seed=42):
        event = active_attack_events(
            MODEL, "mitre-demo", step_index=2, time_seconds=10, step_seconds=5, seed=seed,
        )[0]
        return dict(event, legitimate_loss_ratio=0.125, intensity_ratio=1.0,
                    target_resource_pressure=1.0)

    event = event_at()
    flows = [
        {"flow_id": f"short-{i}", "packet_count": 1, "observed_dropped_packets": 0,
         "route": [event["target_id"]]}
        for i in range(2048)
    ]

    def loss_by_flow(inputs, event):
        results, _ = apply_attack_effects(MODEL, inputs, [event], prepared_attack_flows=[])
        return {flow["flow_id"]: flow["observed_dropped_packets"] for flow in results}

    losses = loss_by_flow(flows, event)
    # Для 2048 однопакетных потоков при p = 1/8 ожидается 256 потерь, σ ≈ 15 пакетов.
    assert abs(sum(losses.values()) - 256) <= 60
    assert set(losses.values()) == {0, 1}
    assert loss_by_flow(flows[::-1], event) == losses
    assert loss_by_flow(flows, event_at(seed=7)) != losses
    assert loss_by_flow(flows, dict(event, step_index=3)) != losses
    assert loss_by_flow(flows, dict(event, attack_id="another-event")) != losses


def test_overlapping_events_share_remaining_packets_with_existing_losses():
    event = active_attack_events(
        MODEL, "mitre-demo", step_index=2, time_seconds=10, step_seconds=5, seed=42,
    )[0]
    event.update(legitimate_loss_ratio=0.5, intensity_ratio=1.0, target_resource_pressure=1.0)
    flow = {"flow_id": "short", "packet_count": 4, "observed_dropped_packets": 1,
            "route": [event["target_id"]], "transport": "TCP", "observed_retransmissions": 1}
    (result,), summary = apply_attack_effects(
        MODEL, [flow], [event, dict(event, attack_id="second")], prepared_attack_flows=[],
    )
    assert result["observed_dropped_packets"] == result["observed_retransmissions"] == 4
    assert result["raw_attack_dropped_packets"] == 3
    assert summary["non_attack_legitimate_dropped_packets"] == 1
    assert summary["observed_attack_induced_legitimate_dropped_packets"] == 3
    assert summary["raw_legitimate_dropped_packets"] == summary["legitimate_dropped_packets"] == 4


def test_attack_catalog_uses_official_mitre_techniques_and_explicit_assumptions() -> None:
    catalog = attack_catalog()
    assert {item["mitre_technique_id"] for item in catalog} == {
        "T1498.001", "T1498.002", "T1499.001", "T1499.002", "T1499.003", "T1110.001", "T0831", "T1529",
        "T1068", "T1046", "T1204", "T1041", "T1464", None,
    }
    power = [item for item in catalog if item["kind"] == "power_attack"]
    assert {item["power_failure_mode"] for item in power} == {
        "brownout_feed_loss", "cyber_shutdown"
    }
    assert all({"T1078", "T0826"}.issubset(item["related_technique_ids"]) for item in power)
    assert next(item for item in power if item["power_failure_mode"] == "brownout_feed_loss")[
        "mitre_technique_id"
    ] == "T0831"
    assert next(item for item in power if item["power_failure_mode"] == "cyber_shutdown")[
        "mitre_technique_id"
    ] == "T1529"
    assert {item["kind"] for item in catalog} == {
        "dos", "ddos", "syn_flood", "brute_force", "power_attack", "dns_flood", "application_flood",
        "bgp_hijack", "network_discovery", "privilege_escalation", "user_execution", "exfiltration", "mobile_network_dos",
        "dhcp_flood",
    }
    assert all(item["mitre_url"].startswith("https://attack.mitre.org/techniques/")
               for item in catalog if item["mitre_technique_id"])
    assert next(item for item in catalog if item["kind"] == "bgp_hijack")["mitre_url"] is None
    assert all(
        item["technical"]["value_origin"] == "scenario_assumption"
        for item in catalog
        if item["kind"] != "brute_force"
    )
    assert all(item["temporal"]["duration_steps"] >= 1 for item in catalog)
    dos = next(item for item in catalog if item["kind"] == "dos")
    ddos = next(item for item in catalog if item["kind"] == "ddos")
    syn = next(item for item in catalog if item["kind"] == "syn_flood")
    assert dos["technical"]["on_wire_size_bytes"] == 512 + 66
    assert ddos["technical"]["on_wire_size_bytes"] == 1_200 + 66
    assert syn["technical"]["packet_size_bytes"] == 40
    assert syn["technical"]["on_wire_size_bytes"] == 84
    brute_force = next(item for item in catalog if item["kind"] == "brute_force")
    assert brute_force["mitre_technique_id"] == "T1110.001"
    assert (
        brute_force["technical"]["value_origin"]
        == "mitre_t1110_001_apt28_procedure_example_lower_bound"
    )
    assert (
        brute_force["technical"]["authentication_attempt_rate_per_second"]
        == MITRE_T1110_001_ATTEMPTS_PER_SECOND
    )
    assert brute_force["technical"]["authentication_attempt_rate_origin"].startswith(
        "mitre_t1110_001_apt28_procedure_example"
    )
    assert brute_force["technical"]["authentication_attempt_rate_reference_url"] == (
        "https://attack.mitre.org/techniques/T1110/001/"
    )
    assert brute_force["technical"]["offered_rate_mbps"] == 0.0
    assert any(item["technique_id"] == "T1110.001" for item in mitre_tensor_mapping_catalog())


def test_gold_routes_mark_critical_nodes_for_human_review() -> None:
    for node_id in ("C1", "SRV_MEDIA", "M1_01"):
        protection = MODEL.graph.nodes[node_id]["critical_protection"]
        assert protection["is_critical"] is True
        assert protection["protection_priority"] == 1
        assert protection["policy"] == "review_gold_service_impact_first"
    assert MODEL.graph.nodes["M1_01"]["sla_grade"] == "gold"


def test_mitre_demo_schedule_and_network_reaction() -> None:
    dynamics = simulate_stationary_dynamics(
        MODEL,
        DynamicsConfig(step_count=10, snapshot_detail="summary", packet_detail="flows", attack_scenario="mitre-demo"),
    )
    snapshots = dynamics["snapshots"]
    active_steps = [snapshot["step_index"] for snapshot in snapshots if snapshot["attacks"]["active"]]
    assert active_steps == [2, 3, 4, 5, 6, 7, 8, 9, 10]
    assert snapshots[0]["attacks"]["attack_rate_mbps"] == 0.0
    assert snapshots[0]["attacks"]["legitimate_loss_ratio"] == 0.0
    assert snapshots[0]["incident_forecast"]["status"] == "monitoring"
    assert snapshots[0]["koopman"]["alert_level"] == "NORMAL"
    assert snapshots[6]["attacks"]["raw_attack_rate_mbps"] == 24_000.0
    assert snapshots[6]["attacks"]["attack_rate_mbps"] == snapshots[6]["attacks"]["raw_attack_rate_mbps"]
    assert snapshots[6]["attacks"]["blocked_attack_rate_mbps"] == 0.0
    baseline = {flow["client_node"]: (flow["route"], flow["server_node"])
                for flow in snapshots[0]["traffic"]["flows"]}
    assert all((flow["route"], flow["server_node"]) == baseline[flow["client_node"]]
               for flow in snapshots[6]["traffic"]["flows"] if not flow.get("is_attack_traffic"))
    assert snapshots[6]["attacks"]["raw_target_resource_pressure"] >= 0.90
    assert snapshots[6]["arbitrator"]["analysis"]["attack_pressure"] > 0.
    assert any(s["incident_forecast"]["status"] == "issued" for s in snapshots[3:7])
    assert {event["kind"] for event in snapshots[7]["attacks"]["events"]} == {"brute_force"}
    assert snapshots[7]["attacks"]["attack_rate_mbps"] == 0.0
    assert snapshots[10]["attacks"]["active_count"] == 2
    assert {event["kind"] for event in snapshots[10]["attacks"]["events"]} == {"power_attack"}
    assert snapshots[10]["attacks"]["attack_rate_mbps"] == 0.0
    assert snapshots[10]["arbitrator"]["analysis"]["lyapunov_value"] > snapshots[0]["arbitrator"]["analysis"]["lyapunov_value"]
    assert snapshots[10]["arbitrator"]["recommendation"]["execution_mode"] == "human_only"


def test_slow_brute_force_is_safe_authentication_telemetry() -> None:
    dynamics = simulate_stationary_dynamics(
        MODEL,
        DynamicsConfig(step_count=4, snapshot_detail="summary", packet_detail="flows", attack_scenario="mitre-demo"),
    )
    snapshot = dynamics["snapshots"][4]
    assert {event["kind"] for event in snapshot["attacks"]["events"]} == {"brute_force"}
    assert snapshot["attacks"]["attack_rate_mbps"] == 0.0
    assert snapshot["attacks"]["legitimate_loss_ratio"] == 0.0
    assert snapshot["attacks"]["authentication_failure_rate_per_second"] > 0.0
    assert (
        snapshot["attacks"]["authentication_failure_rate_per_second"]
        <= MITRE_T1110_001_ATTEMPTS_PER_SECOND
    )
    observation = snapshot["attacks"]["target_observations"][0]
    reading, = snapshot["attacks"]["signature_observations"]
    assert reading["signals"]["authentication_failure_rate_per_second"] == (
        snapshot["attacks"]["authentication_failure_rate_per_second"]
    )
    assert observation["authentication_parameter_origin"].startswith(
        "mitre_t1110_001_apt28_procedure_example"
    )
    assert observation["authentication_parameter_reference_url"] == (
        "https://attack.mitre.org/techniques/T1110/001/"
    )
    assert not [flow for flow in snapshot["traffic"]["flows"] if flow.get("is_attack_traffic")]
    state = snapshot["state_vector"]
    rate_index = state["metric_names"].index("OBS.authentication_failure_rate_per_second")
    assert state["vector"][rate_index] > 0.0
    assert snapshot["arbitrator"]["analysis"]["state_hausdorff"]["higher_is_worse"] is True


def test_attack_flows_are_visible_and_separate_from_legitimate_flows() -> None:
    dynamics = simulate_stationary_dynamics(
        MODEL,
        DynamicsConfig(step_count=3, snapshot_detail="summary", packet_detail="flows", attack_scenario="mitre-demo"),
    )
    flows = dynamics["snapshots"][3]["traffic"]["flows"]
    attack_flows = [flow for flow in flows if flow.get("is_attack_traffic")]
    legitimate_flows = [flow for flow in flows if not flow.get("is_attack_traffic")]
    assert len(legitimate_flows) == SUBSCRIBER_COUNT
    assert {flow["application"] for flow in attack_flows} == {"ATTACK_DOS"}
    assert all(flow["mitre_technique_id"] == "T1498.001" for flow in attack_flows)
    assert len({profile.attack_id for profile in MITRE_DEMO_ATTACKS}) == len(MITRE_DEMO_ATTACKS) == 18


def test_koopman_predictor_exports_causal_forecast_and_residual() -> None:
    dynamics = simulate_stationary_dynamics(
        MODEL,
        DynamicsConfig(step_count=6, snapshot_detail="summary", packet_detail="flows", attack_scenario="mitre-demo"),
    )
    t0 = dynamics["snapshots"][0]["koopman"]
    attack = dynamics["snapshots"][6]["koopman"]
    assert t0["training_reference"]["trained_on"] == "ideal_t0_neighbourhood"
    assert t0["training_reference"]["training_sample_count"] == 64
    # Без угрозы расстояние до неё остаётся нулём во всех учебных строках.
    assert t0["training_reference"]["training_rank"] == t0["training_reference"]["nominal_metric_count"] - 1
    assert t0["training_reference"]["training_data_origin"] == "deterministic_synthetic_metric_neighbourhood"
    assert t0["training_reference"]["ideal_operator_spectral_radius"] < 1.0
    assert len(t0["t0_signature"]) == 64
    assert t0["incident_forecast"]["horizons"] == []
    assert t0["reference_distance"] == t0["one_step_residual"] == t0["lyapunov_value"] == 0.0
    issued = [s["incident_forecast"] for s in dynamics["snapshots"] if s["incident_forecast"]["status"] == "issued"]
    assert issued and all(f["issued_step"] == f["detected_step"] + 1 for f in issued)
    assert issued[0]["horizons"][-1]["horizon_seconds"] == 20
    assert attack["baseline_frozen_due_to_threat"] is True
    # Один переход меняет невязку, но не подменяет полноценную оценку оператора.
    assert attack["operator_drift_norm"] == t0["operator_drift_norm"]
    assert attack["one_step_residual"] > 0.0
    assert attack["threat_proximity"]["affected_node_count"] > 0
    assert attack["threat_proximity"]["is_hausdorff_metric"] is False


def test_healthy_run_has_no_false_positive_and_keeps_t0_operator() -> None:
    dynamics = simulate_stationary_dynamics(
        MODEL,
        DynamicsConfig(step_count=10, snapshot_detail="summary", packet_detail="summary", attack_scenario="none"),
    )
    fingerprints = set()
    for revision, snapshot in enumerate(dynamics["snapshots"], start=1):
        koopman = snapshot["koopman"]
        fingerprints.add(koopman["ideal_operator_fingerprint"])
        assert koopman["analysis_revision"] == revision
        assert koopman["incident_forecast"]["status"] == "monitoring"
        assert not koopman["incident_forecast"]["horizons"]
        assert koopman["alert_level"] == "NORMAL"
        # Эталон t0 неизменен, рабочее правило учится на исправном трафике.
        assert koopman["online_baseline_update_applied"] is (snapshot["step_index"] > 0)
        assert koopman["operator_revision_after_update"] == snapshot["step_index"]
        assert snapshot["arbitrator"]["recommendation"]["action"] == "OBSERVE"
    assert len(fingerprints) == 1


def test_reflection_ddos_separates_trigger_and_amplified_response_routes() -> None:
    dynamics = simulate_stationary_dynamics(
        MODEL,
        DynamicsConfig(
            step_count=6,
            snapshot_detail="summary",
            packet_detail="sample",
            packet_sample_limit=64,
            attack_scenario="mitre-demo",
        ),
    )
    snapshot = dynamics["snapshots"][6]
    event = next(item for item in snapshot["attacks"]["events"] if item["kind"] == "ddos")
    assert event["request_routes"]
    assert event["response_routes"]
    assert all(route[0] in event["ingress_nodes"] for route in event["request_routes"])
    assert all(route[-1] in event["external_response_ingress_nodes"] for route in event["request_routes"])
    assert all(route[0] in event["external_response_ingress_nodes"] for route in event["response_routes"])
    assert all(route[-1] == "SRV_MEDIA" for route in event["response_routes"])
    assert all(
        path_uses_only_data_plane_transit(MODEL, route)
        for route in event["request_routes"] + event["response_routes"]
    )
    assert event["effective_request_rate_mbps"] == event["effective_response_rate_mbps"] / 80.0
    assert event["external_segment_modeled"] is False
    reflected_packet = next(
        packet
        for packet in snapshot["traffic"]["packet_sample"]
        if packet.get("application") == "ATTACK_DDOS"
    )
    assert reflected_packet["ipv4"]["src_ip"].startswith("198.51.100.")
    assert reflected_packet["attack"]["operator_ingress_node"] in event[
        "external_response_ingress_nodes"
    ]


def test_t0_training_is_independent_of_snapshot_export_mode() -> None:
    common = dict(step_count=2, snapshot_detail="summary", packet_detail="summary", attack_scenario="mitre-demo")
    with_t0 = simulate_stationary_dynamics(MODEL, DynamicsConfig(include_t0=True, **common))
    without_t0 = simulate_stationary_dynamics(MODEL, DynamicsConfig(include_t0=False, **common))
    assert with_t0["snapshots"][0]["koopman"]["t0_signature"] == without_t0["snapshots"][0]["koopman"]["t0_signature"]
    assert without_t0["snapshots"][0]["step_index"] == 1
    assert [s["incident_forecast"] for s in without_t0["snapshots"]] == [
        s["incident_forecast"] for s in with_t0["snapshots"][1:]]


def test_subscribers_have_explicit_recovery_priority() -> None:
    expected = {"gold": 1, "silver": 2, "bronze": 3}
    for _, attrs in MODEL.graph.nodes(data=True):
        if attrs.get("level") == "L1":
            assert attrs["recovery_priority"] == expected[attrs["sla_grade"]]


def test_power_runtime_separates_ups_ride_through_from_cyber_shutdown() -> None:
    dynamics = simulate_stationary_dynamics(
        MODEL,
        DynamicsConfig(
            step_count=12,
            snapshot_detail="summary",
            packet_detail="flows",
            attack_scenario="mitre-demo",
        ),
    )
    onset = dynamics["snapshots"][10]
    runtime = {
        item["target_id"]: item for item in onset["attacks"]["power_runtime_state"]
    }
    a3 = runtime["A3"]
    rtc = runtime["SRV_RTC"]
    assert a3["failure_mode"] == "brownout_feed_loss"
    assert a3["ups_on_battery"] is True
    assert a3["ride_through_active"] is True
    assert a3["input_voltage_ratio"] < 1.0
    assert a3["power_output_availability_ratio"] == 1.0
    assert a3["service_availability_ratio"] == 1.0
    assert rtc["failure_mode"] == "cyber_shutdown"
    assert rtc["input_voltage_ratio"] == 1.0
    assert rtc["power_output_availability_ratio"] == 1.0
    assert rtc["service_availability_ratio"] == 0.0

    observations = {
        item["target_id"]: item for item in onset["attacks"]["target_observations"]
    }
    assert observations["A3"]["estimated_availability_ratio"] == 1.0
    assert observations["A3"]["ups_on_battery"] is True
    assert observations["SRV_RTC"]["estimated_availability_ratio"] == 0.0
    assert observations["SRV_RTC"]["estimated_power_availability_ratio"] == 1.0
    assert "routing" not in onset["attacks"]
    assert onset["arbitrator"]["recommendation"]["execution_mode"] == "human_only"

    recovery = dynamics["snapshots"][11]
    recovery_runtime = {
        item["target_id"]: item
        for item in recovery["attacks"]["power_runtime_state"]
    }
    assert {event["kind"] for event in recovery["attacks"]["events"]
            if not event.get("is_recovery_effect")} == {"dns_flood"}
    assert recovery_runtime["A3"]["phase"] == "battery_recharge"
    assert recovery_runtime["A3"]["service_availability_ratio"] == 1.0
    assert recovery_runtime["SRV_RTC"]["phase"] == "rebooting"
    assert recovery_runtime["SRV_RTC"]["service_availability_ratio"] == 0.0

    for snapshot in dynamics["snapshots"]:
        attack = snapshot["attacks"]
        assert attack["raw_legitimate_dropped_packets"] == (
            attack["legitimate_dropped_packets"]
            + attack["prevented_legitimate_dropped_packets"]
        )
        assert attack["legitimate_dropped_packets"] == (
            attack["observed_attack_induced_legitimate_dropped_packets"]
            + attack["non_attack_legitimate_dropped_packets"]
        )


@pytest.mark.parametrize("origin", ["subscriber", "external"])
@pytest.mark.parametrize("target,expected_role", [
    ("subscriber", "mobile-subscriber"), ("router", "core-router"), ("server", "service-server"),
])
def test_controlled_scenario_changes_target_measurements_and_preserves_topology(origin, target, expected_role):
    nodes, edges = set(MODEL.graph), set(MODEL.graph.edges)
    config = DynamicsConfig(attack_scenario="sequential", attack_origin=origin, attack_target=target,
                            attack_intensity="high", step_count=12)
    catalog = attack_catalog(MODEL, config.attack_scenario, config=config)
    first = catalog[0]["temporal"]["start_step"]
    assert first > 4

    def events_at(step):
        return active_attack_events(MODEL, config.attack_scenario, step_index=step,
                                    time_seconds=2 * step, step_seconds=2, config=config)

    assert not events_at(0)
    event, = events_at(first)
    assert event["scenario_origin"] == origin and event["scenario_target"] == target
    assert event["target_type"] == expected_role
    route, = event["routes"]
    source, dest = event["scenario_source_id"], event["target_id"]
    assert source != dest and route[-1] == dest
    assert path_uses_only_data_plane_transit(MODEL, route)
    assert all(MODEL.graph.has_edge(a, b) for a, b in zip(route, route[1:]))
    packet_snapshot = simulate_packet_snapshot(MODEL, step_index=first, time_seconds=2 * first,
                                              step_seconds=2, attack_events=[event])
    flow, = [item for item in packet_snapshot["flows"] if item["is_attack_traffic"]]
    sample, = [item for item in packet_snapshot["packet_sample"] if item["application"] == "ATTACK_SYN"]
    assert sample["ipv4"]["src_ip"] == flow["client_ip"]
    assert any(item["attack_latency_penalty_ms"] > 0 for item in packet_snapshot["flows"]
               if not item["is_attack_traffic"] and dest in item["route"])
    if origin == "subscriber":
        assert MODEL.graph.nodes[source]["level"] == "L1"
        assert event["scenario_path"] == route and route[0] == source
    else:
        assert source not in MODEL.graph
        assert MODEL.graph.nodes[route[0]]["role"] == "core-router"
        assert event["scenario_path"] == [source, *route]
        assert flow["operator_ingress_node"] == route[0]
        assert flow["client_ip"].startswith("192.0.2.")
    assert event["scenario_path"] == catalog[0]["scenario_path"]
    observed = packet_snapshot["attack_state"]
    observation, = observed["target_observations"]
    assert observation["target_id"] == dest
    assert observation["estimated_queue_utilization_percent"] > 0
    reading, = observed["signature_observations"]
    assert reading["sensor_node_id"] == dest
    assert not any(key.startswith("scenario_") for key in reading["signals"])
    assert match_attack_signature(reading["signals"])["kind"] == "syn_flood"
    assert (nodes, edges) == (set(MODEL.graph), set(MODEL.graph.edges))


def test_old_external_sample_requires_source_address_and_physical_route():
    flow = {"transport": "TCP", "traffic_kind": "syn_flood", "route": ["C5", "C2"],
            "external_reflector_traffic": True, "client_ip": None, "server_ip": None,
            "flow_id": "example", "application": "ATTACK_SYN"}
    identities = build_network_identities(MODEL)
    assert _attack_packet_samples(flow, identities, MODEL, 1) == []
    flow["client_ip"] = "192.0.2.3"
    sample, = _attack_packet_samples(flow, identities, MODEL, 1)
    assert sample["ipv4"]["src_ip"] == flow["client_ip"]
    assert sample["ipv4"]["dst_ip"] == identities["C2"].ip
    assert _attack_packet_samples(dict(flow, route=None), identities, MODEL, 1) == []
