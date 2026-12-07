import math
from dataclasses import replace

import pytest

from src.gnet9.attacks import active_attack_events, attack_catalog
from src.gnet9.dynamics import DynamicsConfig, simulate_stationary_dynamics
from src.gnet9.topology_builder import GNetBaselineBuilder


def catalog(config):
    return attack_catalog(scenario=config.attack_scenario, config=config)


@pytest.mark.parametrize("seconds", [1, 2, 10])
@pytest.mark.parametrize("mode", ["sequential", "overlap"])
def test_seeded_calendar_preserves_prefix_and_requested_concurrency(seconds, mode):
    config = DynamicsConfig(step_seconds=seconds, step_count=80, attack_scenario=mode)
    events = catalog(config)
    extended = catalog(replace(config, step_count=700))
    assert events and events == [e for e in extended if e["temporal"]["start_step"] <= 80]
    assert len({e["attack_id"] for e in extended}) == len(extended)
    assert min(e["temporal"]["start_step"] for e in events) > 4
    active = [sum(e["temporal"]["start_step"] <= step
                  < e["temporal"]["start_step"] + e["temporal"]["duration_steps"] for e in events)
              for step in range(81)]
    if mode == "sequential":
        assert max(active) == 1
    else:
        assert max(active) >= 2
    assert not catalog(replace(config, step_count=2))


def test_level_controls_physical_waits_and_modeled_peak_separately():
    model = GNetBaselineBuilder().build()
    base = DynamicsConfig(step_seconds=2, step_count=200, attack_scenario="overlap")
    counts, peaks = [], []
    for level, mean, amplitude in [("low", 24, .65), ("medium", 12, .82), ("high", 6, 1)]:
        config = replace(base, attack_intensity=level)
        params = config.to_dict()["arrival_schedule"]
        assert params["scale_seconds"] * math.gamma(1 + 1 / params["shape"]) == pytest.approx(mean)
        entries = catalog(config)
        entry = next(e for e in entries if e["kind"] == "ddos")
        step = entry["temporal"]["start_step"] + entry["temporal"]["duration_steps"] - 1
        current = active_attack_events(model, config.attack_scenario, step_index=step,
                                       time_seconds=step * 2, step_seconds=2, config=config)
        event = next(e for e in current if e["attack_id"] == entry["attack_id"])
        assert event["intensity_ratio"] == pytest.approx(amplitude)
        assert event["effective_offered_rate_mbps"] == pytest.approx(
            entry["technical"]["offered_rate_mbps"] * amplitude)
        counts.append(len(entries))
        peaks.append(event["effective_offered_rate_mbps"])
    assert counts[0] < counts[1] < counts[2]
    assert peaks[0] < peaks[1] < peaks[2]


def test_reference_and_clean_training_ignore_future_events():
    model = GNetBaselineBuilder().build()
    config = DynamicsConfig(step_seconds=2, step_count=4, packet_detail="summary", snapshot_detail="summary")
    healthy = simulate_stationary_dynamics(model, config)
    overlap = simulate_stationary_dynamics(model, replace(config, attack_scenario="overlap", step_count=8,
                                                         attack_intensity="high"))
    assert overlap["attack_catalog"]
    for a, b in zip(healthy["snapshots"], overlap["snapshots"]):
        assert a["koopman"]["ideal_operator_fingerprint"] == b["koopman"]["ideal_operator_fingerprint"]
        assert a["state_vector"] == b["state_vector"]
        assert a["incident_forecast"] == b["incident_forecast"]
        assert a["training"] == b["training"]
        assert a["training"]["nominal_transitions"] == a["step_index"]
