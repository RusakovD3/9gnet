"""Проверки гипотез только по наблюдаемым числам стенда."""

import pytest

from src.gnet9.attack_signatures import match_attack_signature
from src.gnet9.attacks import (active_attack_events, advance_power_runtime_state, apply_attack_effects,
                               build_current_attack_flows)
from src.gnet9.incident_analysis import capture_incident_evidence, interpret_incident, refresh_incident_evidence
from src.gnet9.incident_forecast import measured_signatures
from src.gnet9.topology_builder import GNetBaselineBuilder


MODEL = GNetBaselineBuilder().build()
OFFLINE = {
    "power_control_anomaly_ratio": .72, "ups_input_voltage_ratio": 1.,
    "power_output_availability_ratio": 1., "service_availability_ratio": 0.,
    "host_powered_on": 0, "host_boot_in_progress": 0,
}


def _interpret(signals, **labels):
    observed = [{"sensor_node_id": "C1", "signals": signals, **labels}]
    evidence = capture_incident_evidence(observed, {}, MODEL, step_index=5)
    return interpret_incident(evidence, step_seconds=2, spectral_radius=.8)


@pytest.mark.parametrize("changes", [{}, {"host_powered_on": 1, "host_boot_in_progress": 1}])
def test_shutdown_or_boot_with_independent_availability_and_voltage_is_only_a_hypothesis(changes):
    result = _interpret(OFFLINE | changes, attack_id="1", mitre_technique_id="T0831")
    assert result == _interpret(OFFLINE | changes, attack_id="2", mitre_technique_id="T1046")
    row, = result["classifications"]
    assert row["kind"] == "power_attack" and row["technique_id"] == "T1529"
    assert row["mitre_technique_candidates"] == ["T1529"]
    phase, = [stage for stage in result["kill_chain"] if stage["status"] == "hypothesis"]
    assert phase["level"] == "L2" and phase["evidence_levels"] == ["L2", "L6"]
    assert result["probability_is_calibrated"] is False


@pytest.mark.parametrize("signals", [
    {"power_control_anomaly_ratio": .72},
    {"power_voltage_sag_ratio": .2},
    OFFLINE | {"ups_input_voltage_ratio": .87},
    OFFLINE | {"power_voltage_sag_ratio": .2},
    OFFLINE | {"host_powered_on": 1},
    OFFLINE | {"host_boot_in_progress": 1},
    OFFLINE | {"power_output_availability_ratio": 0},
    OFFLINE | {"service_availability_ratio": 1},
    OFFLINE | {"service_availability_ratio": float("nan")},
    OFFLINE | {"power_control_anomaly_ratio": .01},
    OFFLINE | {"power_control_anomaly_ratio": 2},
    *[{k: v for k, v in OFFLINE.items() if k != missing} for missing in OFFLINE],
])
def test_ambiguous_or_incomplete_power_evidence_does_not_name_a_technique(signals):
    row, = _interpret(signals)["classifications"]
    assert row["technique_id"] is None
    assert row["mitre_technique_candidates"] == []


def test_healthy_power_context_alone_never_raises_an_alarm():
    healthy = dict(OFFLINE, power_control_anomaly_ratio=0., service_availability_ratio=1., host_powered_on=1)
    sample = {"sensor_node_id": "C1", "signals": healthy}
    assert measured_signatures({"signature_observations": [sample]}) == []
    sample["signals"] = dict(healthy, service_availability_ratio=0., host_powered_on=0)
    assert len(measured_signatures({"signature_observations": [sample]})) == 1


def test_scan_does_not_replace_missing_control_evidence():
    signals = {"power_control_anomaly_ratio": .72, "distinct_probed_services_count": 8,
               "service_availability_ratio": 1, "host_powered_on": 1, "host_boot_in_progress": 0}
    row, = _interpret(signals)["classifications"]
    assert row["mitre_technique_candidates"] == ["T1046"]


def test_transition_to_boot_keeps_the_same_power_channel():
    samples = [{"sensor_node_id": "C1", "signals": OFFLINE}]
    evidence = capture_incident_evidence(samples, {}, MODEL, step_index=5)
    boot = dict(OFFLINE, host_powered_on=1, host_boot_in_progress=1)
    current = refresh_incident_evidence(evidence, [{"sensor_node_id": "C1", "signals": boot}],
                                        {}, MODEL, step_index=6)
    row, = interpret_incident(current, step_seconds=2, spectral_radius=.8)["classifications"]
    assert row["step_index"] == 6 and row["observed_values"]["host_boot_in_progress"] == 1


def test_power_runtime_delivers_instrument_readings_without_scenario_labels():
    time = dict(step_index=10, time_seconds=50, step_seconds=5)
    pulses = active_attack_events(MODEL, "mitre-demo", **time)
    runtime = {}
    events, states = advance_power_runtime_state(MODEL, pulses, runtime, **time)
    for event in events:
        event.update(mitre_technique_id="T1046", power_failure_mode="hidden")
    _, attacks = apply_attack_effects(MODEL, [], events, power_runtime_state=states)
    samples = {s["sensor_node_id"]: s["signals"] for s in attacks["signature_observations"]}
    rtc = samples["SRV_RTC"]
    assert rtc["service_availability_ratio"] == 0 and rtc["host_powered_on"] == 0
    assert rtc["ups_input_voltage_ratio"] == rtc["power_output_availability_ratio"] == 1
    assert rtc["host_boot_in_progress"] == 0
    assert _interpret(rtc)["classifications"][0]["technique_id"] == "T1529"
    ups = samples["A3"]
    assert ups["service_availability_ratio"] == 1 and ups["host_powered_on"] == 1
    assert ups["power_voltage_sag_ratio"] == pytest.approx(1 - states["A3"]["input_voltage_ratio"])
    assert _interpret(ups)["classifications"][0]["technique_id"] is None
    _, recovered = advance_power_runtime_state(MODEL, [], runtime, step_index=11, time_seconds=55, step_seconds=5)
    assert recovered["SRV_RTC"]["host_boot_in_progress"] == 1


@pytest.mark.parametrize("step, expected_syn", [(5, False), (8, True)])
def test_port_sensor_counts_only_observed_syn_packets(step, expected_syn):
    pulses = active_attack_events(MODEL, "mitre-demo", step_index=step, time_seconds=5 * step, step_seconds=5)
    flows = build_current_attack_flows(pulses)
    assert flows
    for flow in flows:
        assert flow["syn_packets"] == (flow["packet_count"] if expected_syn else 0)


def test_direct_distributed_and_reflected_streams_have_different_mechanisms():
    signals = {"traffic_acceleration_ratio": .9, "target_concentration_ratio": .9,
               "suspicious_source_count": 4, "source_entropy_ratio": .4,
               "observed_packet_rate_pps": 15000, "observed_ingress_count": 4}
    direct, = _interpret(signals)["classifications"]
    reflected, = _interpret(signals | {"observed_reflection_ratio": .95})["classifications"]
    assert direct["attack_family"] == reflected["attack_family"] == "ddos"
    assert direct["technique_id"] == "T1498.001"
    assert reflected["technique_id"] == "T1498.002"
    assert "DNS" not in reflected["attack_label_ru"]
    dns = match_attack_signature(signals | {"observed_reflection_ratio": .95, "dns_response_ratio": .95})
    assert "DNS" in dns["attack_label_ru"]


def test_queue_hadamard_uses_time_aligned_samples_and_no_unrelated_queue():
    def snapshot(packets):
        readings = [{"sensor_node_id": "C1", "signals": {"syn_backlog_growth_ratio": .9}},
                    {"sensor_node_id": "C2", "signals": {"distinct_probed_services_count": 12}}]
        state = {"nodes": [{"id": target, "metrics": {"mean_queue_packets": packets}}
                           for target in ("C1", "C2")]}
        return readings, state, MODEL

    evidence = capture_incident_evidence(*snapshot(3), step_index=5)
    current = refresh_incident_evidence(evidence, *snapshot(1), step_index=6)
    syn, scan = interpret_incident(current, step_seconds=2, spectral_radius=.8)["classifications"]
    # При q=1 и 3 доли насыщения 1/2 и 3/4. Лаги 1 и 0,85, предел вклада 0,2.
    expected = .2 * (.5 + .85 * .75) / 1.85
    assert syn["hadamard_weights"]["T1499.001"]["queue"] == pytest.approx(expected)
    assert scan["hadamard_weights"]["T1046"]["queue"] == 0
    assert sum(syn["hadamard_terms"]["T1499.001"]["queue"]) == pytest.approx(expected)
