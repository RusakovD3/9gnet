"""Перемотка карты показывает только доступные к выбранному времени измерения."""

from copy import deepcopy

import matplotlib.pyplot as plt
from matplotlib.backend_bases import KeyEvent
import pytest

from src.gnet9.flow_visualizer import ServiceFlowWindow
from src.gnet9.security_dashboard import SecurityTimeline, build_security_dashboard
from src.gnet9.topology_builder import GNetBaselineBuilder


TARGET = "SRV_MEDIA"
PATH = ["M3_40", "RAN5", "A1", "C1", TARGET]


def _reading(value):
    return {"metric_id": "target_resource_utilization_percent", "observed_value": value,
            "threshold": 85, "compliant": None if value is None else value <= 85}


@pytest.fixture
def samples():
    pending = {"incident_id": "OBS-22-1", "target_ids": [TARGET], "detected_step": 22,
               "detected_time_seconds": 44}
    criterion = dict(_reading(84), label_ru="Загрузка ресурса", unit="%", comparison="lte",
                     first_forecast_breach_seconds=48, threshold_source="GNet9_model_step_budget",
                     forecast=[{"target_step": i, "target_time_seconds": i * 2,
                                "predicted_value": forecast, "forecast_source": "incident_koopman_target_projection",
                                "observed_value": 98765} for i, forecast in [(24, 100), (25, 87.7)]])
    origin = {"observed_path": PATH, "source_confirmed": False, "origin": "subscriber",
              "reason_ru": "Рост на входе."}
    issued = {
        **pending, "issued_step": 23, "issued_time_seconds": 46,
        "target_objectives": [{"target_id": TARGET, "level": "L0", "criteria": [criterion],
                               "dependencies": [{"grade": "gold", "service": "voice", "flow_count": 14}]}],
        "interpretation": {"classifications": [{"target_id": TARGET, "kind": "application_flood",
            "level": "L0", "mitre_technique_candidates": [], "origin_hypothesis": origin}]},
        "recommendation": {"action": "VERIFY", "sla_priority_order": ["gold", "silver", "bronze"],
                           "steps_ru": ["Проверьте журнал."], "source_confirmation_required": True,
                           "sla_observation": {"tiers": [{"sla_grade": "gold", "flow_count": 48,
                                                          "sla_compliant_flow_count": 25}]}},
        "game_theory": {"economics": {"costs_by_action": {"VERIFY": {
            "capex_points": 8, "opex_points_per_second": .75, "horizon_seconds": 20, "total_cost_points": 23}}}},
    }
    result = []
    for step, value, status in zip(range(21, 26), (None, 62, 84, 100, None),
                                   ("monitoring", "pending", "issued", "active", "monitoring")):
        result.append({
            "step_index": step, "time_seconds": step * 2,
            "target_objective_observations": {TARGET: [_reading(value)], "C1": [_reading(11)]},
            "incident_forecast": {"status": status, "cases": [issued] if step == 23 else [],
                                  "pending_cases": [pending] if step == 22 else [],
                                  "active_case_ids": [pending["incident_id"]] if 22 <= step <= 24 else []},
            "traffic": {"flows": [{"route": ["C2", "C1"], "wire_bytes": 1000, "packet_count": 10,
                                   "application": "ATTACK_SYN", "is_attack_traffic": True}]},
            "attacks": {"events": [{"target_id": "SECRET", "routes": [["C2", "C1"]]}]},
        })
    return result


def test_current_target_and_original_forecast_are_separate_and_causal(samples):
    before = deepcopy(samples)
    pending, = build_security_dashboard(samples, 1)["alarms"]
    assert pending["telemetry"]["observed_value"] == 62 and pending["routes"] == []
    issued, = build_security_dashboard(samples, 2)["alarms"]
    assert issued["routes"] == [PATH] and issued["source_confirmed"] is False
    assert issued["telemetry"]["observed_value"] == 84
    assert "98765" not in str(issued) and "SECRET" not in str(issued)
    assert all(not p["due"] and p["observed_value"] is None for p in issued["telemetry"]["forecast"])
    current, = build_security_dashboard(samples, 3)["alarms"]
    assert current["telemetry"]["observed_value"] == current["telemetry"]["predicted_value"] == 100
    assert current["telemetry"]["compliant"] is False
    assert "сейчас в пределах" not in str(current)
    last, = build_security_dashboard(samples, 4)["alarms"]
    assert last["phase"] == "history" and last["telemetry"]["predicted_value"] == 87.7
    assert last["telemetry"]["observed_value"] is None
    assert [p["observed_value"] for p in last["telemetry"]["forecast"]] == [100, None]
    assert samples == before
    samples[3]["time_seconds"] += 1
    shifted, = build_security_dashboard(samples, 3)["alarms"]
    assert shifted["telemetry"]["predicted_value"] is None
    assert shifted["telemetry"]["forecast"][0]["observed_value"] is None
    assert build_security_dashboard(samples, 2)["alarms"] == [issued]


def test_index_rewinds_classification_updates_and_preserves_both_observed_branches(samples):
    case = samples[2]["incident_forecast"]["cases"][0]
    origin = case["interpretation"]["classifications"][0]["origin_hypothesis"]
    paths = [PATH, ["C5", "C2", "C1", TARGET]]
    origin.update(origin="mixed", observed_paths=paths)
    review = {"incident_id": case["incident_id"], "step_index": 24, "time_seconds": 48,
              "interpretation": {"classifications": [
                  {"kind": "application_flood", "target_id": TARGET, "technique_id": "T1499.003"}]}}
    samples[3]["incident_forecast"]["classification_updates"] = [review]
    timeline = SecurityTimeline(samples)
    active, = timeline.dashboard(3)["alarms"]
    assert active["routes"] == paths and active["source_ids"] == ["M3_40", "C5"]
    assert active["latest_review"]["time_seconds"] == 48
    active["routes"].clear()
    issued, = timeline.dashboard(2)["alarms"]
    assert "latest_review" not in issued
    assert issued["routes"] == paths and issued["telemetry"]["forecast"][0]["observed_value"] is None
    assert timeline.dashboard(1) == build_security_dashboard(samples[:2], 1)


def test_incident_navigation_and_dashed_hypothesis_with_rewind(samples, tmp_path):
    last = samples[-1]["incident_forecast"]
    last.update(status="pending", pending_cases=[{"incident_id": "OBS-25-1", "target_ids": ["C1"]}])
    window = ServiceFlowWindow(GNetBaselineBuilder().build(), samples)
    try:
        window.fig.set_size_inches(19.2, 10.8)
        panel = window.security_panel
        canvas = window.fig.canvas
        canvas.draw()
        window._on_key(KeyEvent("key_press_event", canvas, key="pagedown"))
        assert window.step_index == 1 and panel.selected["incident_id"] == "OBS-22-1"
        assert not window.selected_routes.get_segments() and not window.flow_lines.get_segments()
        window._select_step(3)
        assert len(window.selected_routes.get_segments()) == len(PATH) - 1
        assert window.selected_routes.get_linestyles()[0][1] is not None
        assert not window.attack_routes.get_segments()
        text = " ".join(t.get_text() for axis in panel.axes.values() for t in axis.texts)
        for token in ("OBS-22-1", "SRV_MEDIA", "L0", "100%", "46 с", "23 усл. ед.", "25 из 48", "14"):
            assert token in text
        assert "источник не подтверждён" in text.lower()
        window._select_step(4)
        assert panel.selected["incident_id"] == "OBS-22-1"
        assert any("Нет замера" in t.get_text() for t in panel.axes["chain"].texts)
        window.fig.savefig(tmp_path / "missing.png")
        window._on_key(KeyEvent("key_press_event", canvas, key="pageup"))
        assert window.step_index == 1 and panel.selected["routes"] == []
        assert "23 усл. ед." not in " ".join(panel._recommendation_lines())
        assert not window.selected_routes.get_segments()
        window._on_key(KeyEvent("key_press_event", canvas, key="pagedown"))
        assert window.step_index == 4 and panel.selected["incident_id"] == "OBS-25-1"
    finally:
        plt.close(window.fig)
