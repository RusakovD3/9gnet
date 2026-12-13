"""Порог цели, привязка маршрута и ретроспективная проверка в компактном режиме."""

from copy import deepcopy
from types import SimpleNamespace

import networkx as nx

from src.gnet9.target_objectives import TargetObjectiveMonitor, compare_target_objectives


def setup_model():
    graph = nx.Graph()
    graph.add_node("C1", role="core-router", level="L2")
    graph.add_node("S", role="service-server", level="L0")
    graph.add_node("M", role="mobile-subscriber", level="L1", d0sl_policy={"name": "L1_GOLD_VOICE"})
    return SimpleNamespace(graph=graph)


def sample(step, delay, dropped=0):
    metric = {"observed_value": delay, "budget_value": 20, "comparison": "lte", "unit": "ms",
              "label_ru": "Задержка", "compliant": delay <= 20, "evidence": "modeled"}
    flow = {"client_node": "M", "flow_id": f"M-voice-{step}", "server_node": "S",
            "route": ["S", "C1", "M"], "traffic_kind": "voice", "sla_grade": "gold",
            "packet_count": 10, "observed_dropped_packets": dropped, "interval_seconds": 2,
            "slo_evaluation": {"metrics": {"one_way_media_latency_ms": metric}, "compliant": delay <= 20}}
    return {"step_index": step, "time_seconds": step * 2, "attacks": {"events": [{"future": 999}]},
            "traffic": {"flows": [flow, {**flow, "client_node": "OTHER", "route": ["S", "OTHER"]},
                                 {**flow, "is_attack_traffic": True}],
                        "network_state": {"nodes": [{"id": "C1", "metrics": {"utilization_ratio": .4}},
                                                    {"id": "S", "metrics": {"cpu_load_percent": 30}}]}}}


def forecast(step, *targets):
    horizons = [{"target_step": step+i, "target_time_seconds": 2*(step+i), "horizon_seconds": 2*i,
                 "metrics": {"OBS.maximum_target_utilization_percent": 95.}}
                for i in [1, 2]]
    return {"status": "issued", "target_ids": list(targets), "horizons": horizons,
            "cases": [{"target_ids": [t], "horizons": horizons, "target_utilization_ids": [t],
                       "issued_step": step, "issued_time_seconds": 2*step} for t in targets]}


def test_per_subscriber_warning_pairs_future_measurement_even_after_removing_flows():
    monitor = TargetObjectiveMonitor()
    model = setup_model()
    issue = sample(1, 18)
    incident = forecast(1, "M")
    warning = {"criterion": "one_way_media_latency_ms", "flow_id": "M", "service": "voice",
               "target_time_seconds": 4, "predicted_value": 22, "predicted_budget": 20,
               "forecast_source": "shared_route_delay_translation"}
    monitor.observe(model, issue, incident, [warning])
    objective, = incident["cases"][0]["target_objectives"]
    criterion = next(c for c in objective["criteria"] if c["metric_id"] == warning["criterion"])
    assert criterion["observed_value"] == 18 and criterion["threshold"] == 20
    assert criterion["flow_id"] == "M-voice-1" and criterion["service"] == "voice"
    assert criterion["first_forecast_breach_seconds"] == 4
    before = deepcopy(incident)
    future = sample(2, 24)
    monitor.observe(model, future, {"status": "monitoring"}, [])
    future["traffic"].pop("flows")
    scored, = compare_target_objectives([objective], {(2, 4): future})
    checked = next(c for c in scored["criteria"] if c["metric_id"] == warning["criterion"])
    assert checked["forecast"][0]["observed_value"] == 24
    assert checked["forecast"][0]["observed_compliant"] is False
    assert checked["forecast"][1]["observed_value"] is None
    assert incident == before


def test_router_route_scope_and_missing_target_sensor():
    monitor = TargetObjectiveMonitor()
    incident = forecast(1, "S", "C1")
    current = sample(1, 24)
    current["attacks"]["target_observations"] = [{"target_id": "S", "estimated_resource_utilization_percent": 80}]
    monitor.observe(setup_model(), current, incident, [])
    server, router = (c["target_objectives"][0] for c in incident["cases"])
    dependencies, = router["dependencies"]
    assert dependencies["flow_count"] == 1 and dependencies["failed_flow_count"] == 1
    assert dependencies["routes"] == [["S", "C1", "M"]]
    load = next(c for c in server["criteria"] if c["metric_id"] == "target_resource_utilization_percent")
    assert load["observed_value"] == 80 and load["first_forecast_breach_seconds"] == 4
    missing = next(c for c in router["criteria"] if c["metric_id"] == load["metric_id"])
    assert missing["observed_value"] is None and missing["compliant"] is None
    assert "model" in load["threshold_source"]
    assert "Попков" not in load["threshold_source"]

def test_popkov_requires_matching_media_host_unit_window_and_time():
    model = setup_model()
    model.graph.add_node("SRV_MEDIA", role="service-server", level="L0")
    incident = forecast(1, "SRV_MEDIA", "S")
    current = sample(1, 25)
    reading = {"node_id": "SRV_MEDIA", "metric_id": "node_load5", "unit": "processes",
               "window_seconds": 300, "time_seconds": 2, "value": 8}
    current["traffic"]["network_state"]["service_indicator_observations"] = [
        reading, {**reading, "node_id": "S"}, {**reading, "value": 1, "window_seconds": 60},
        {**reading, "unit": "%", "value": 1}, {**reading, "time_seconds": 4, "value": 2}]
    TargetObjectiveMonitor().observe(model, current, incident, [])
    media, other = (c["target_objectives"][0] for c in incident["cases"])
    metric = next(c for c in media["criteria"] if c["metric_id"] == "node_load5")
    assert metric["observed_value"] == 8 and metric["threshold"] == 8
    assert metric["comparison"] == "lt" and metric["compliant"] is False
    assert metric["threshold_source"] == "Popkov_MediaStreamingSLA"
    assert all(c["metric_id"] != "node_load5" for c in other["criteria"])
    current["traffic"]["network_state"]["service_indicator_observations"] = [dict(reading, window_seconds=60)]
    TargetObjectiveMonitor().observe(model, current, incident, [])
    metric = next(c for c in incident["cases"][0]["target_objectives"][0]["criteria"] if c["metric_id"] == "node_load5")
    assert metric["observed_value"] is None and metric["threshold"] is None

def test_subscriber_forecast_exports_fitted_operator_at_each_horizon_and_freezes_at_issue():
    from src.gnet9.service_forecast import ServiceSLAForecaster

    forecaster = ServiceSLAForecaster(2)
    for step, delay in enumerate((12, 14, 16, 18)):
        current = sample(step, delay)
        view = forecaster.observe(current["traffic"]["flows"][:1], time_seconds=2*step,
                                  target_clients={"M"} if step == 3 else ())
    incident = forecast(step, "M")
    TargetObjectiveMonitor().observe(setup_model(), current, incident, view["target_projections"])
    row = next(r for r in incident["target_objectives"][0]["criteria"] if r["metric_id"] == "one_way_media_latency_ms")
    assert [p["predicted_value"] for p in row["forecast"]] == [20, 22]
    assert all(p["forecast_source"] == "healthy_margin_increment" for p in row["forecast"])
    assert all(p["training_pairs_used"] == 1 for p in row["forecast"])
    assert row["first_forecast_breach_seconds"] == 10
    before = deepcopy(row)
    forecaster.observe([sample(4, 1)["traffic"]["flows"][0]], time_seconds=8)
    assert row == before

def test_device_dependency_risk_excludes_forecast_for_other_path_and_other_horizon():
    incident = forecast(1, "C1")
    current = sample(1, 21)
    warnings = [{"flow_id": client, "service": "voice", "grade": "gold", "criterion": "one_way_media_latency_ms",
                 "target_time_seconds": t, "predicted_value": predicted, "predicted_budget": 20,
                 "comparison": "lte", "forecast_source": "healthy_margin_increment"}
                for client, t, predicted in [("M", 4, 21), ("M", 6, 19), ("M", 8, 24), ("OTHER", 6, 25)]]
    TargetObjectiveMonitor().observe(setup_model(), current, incident, warnings)
    dep, = incident["target_objectives"][0]["dependencies"]
    assert [(r["client_node"], r["horizon_seconds"], r["route"]) for r in dep["at_risk_flows"]] == [
        ("M", 0, ["S", "C1", "M"]), ("M", 2, ["S", "C1", "M"])]
