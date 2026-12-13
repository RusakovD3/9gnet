"""После выдачи прогноза гипотеза уточняется на новых показаниях того же канала."""

from copy import deepcopy

import pytest

from src.gnet9.incident_forecast import IncidentMonitor
from src.gnet9.incident_analysis import interpret_incident


def _observe(monitor, step, readings, seconds=2):
    observed = [{"sensor_node_id": "x", "signals": reading} for reading in readings]
    report, due = monitor.observe(step=step, time=seconds * step, signatures=observed,
                                  geometric_targets=[], local=None, runtime_state={}, model=None)
    if due:
        for case, record in zip(report["cases"], due["cases"]):
            case["spectrum"] = {"spectral_radius": .8}
            case["interpretation"] = interpret_incident(record["evidence"], step_seconds=seconds,
                                                         spectral_radius=.8)
    monitor.reassess(report, step_seconds=seconds)
    return report


def _auth(rate):
    return {"authentication_failure_rate_per_second": rate, "authentication_failure_ratio": 1.}


def _egress(rate):
    return {"unusual_egress_bytes_per_second": rate, "established_channel_transfer_ratio": 1.}


@pytest.mark.parametrize("signals, seconds, technique", [
    ([_auth(.03), _auth(.039), _auth(.083)], 2, "T1110.001"),
    ([_egress(15000), _egress(15000), _egress(75000)], 10, "T1041"),
])
def test_reassessment_is_separate_and_retains_earlier_observations(signals, seconds, technique):
    monitor = IncidentMonitor()
    _observe(monitor, 1, [signals[0]], seconds)
    issued = _observe(monitor, 2, [signals[1]], seconds)
    initial = deepcopy(issued)
    assert issued["cases"][0]["interpretation"]["classifications"][0]["technique_id"] is None
    latest = _observe(monitor, 3, [signals[2]], seconds)
    assert latest["status"] == "active" and latest["cases"] == []
    review, = latest["classification_updates"]
    assert review["incident_id"] == "OBS-1-1" and review["step_index"] == 3
    assert review["time_seconds"] == 3 * seconds
    row, = review["interpretation"]["classifications"]
    assert row["technique_id"] == technique and row["observation_count"] == 3
    if technique == "T1041":
        assert row["observed_values"]["observed_channel_volume_bytes"] == 1_050_000
    assert issued == initial


def test_missing_or_ambiguous_continuations_never_borrow_history():
    monitor = IncidentMonitor()
    _observe(monitor, 1, [_auth(.08), _auth(.09)])
    _observe(monitor, 2, [_auth(.08), _auth(.09)])
    assert not _observe(monitor, 3, [_auth(.07), _auth(.10)])["classification_updates"]
    assert not _observe(monitor, 5, [_auth(.07)])["classification_updates"]
    case, = _observe(monitor, 6, [_auth(.08)])["cases"]
    assert case["incident_id"] == "OBS-5-1"
    assert case["interpretation"]["classifications"][0]["observation_count"] == 2
