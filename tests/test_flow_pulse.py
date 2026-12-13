from copy import deepcopy

import pytest

from src.gnet9.service_forecast import ServiceSLAForecaster, combine_operator_warnings


def _media(i, delay, lost, *, limit=150., rate=70.):
    return {"traffic_kind": "voice", "sla_grade": "gold", "client_node": str(i),
            "route": ["S", "X", str(i)], "server_node": "S",
            "packet_count": 100, "observed_dropped_packets": lost,
            "payload_bytes": 25000, "interval_seconds": 2, "arrival_process": "poisson",
            "slo_evaluation": {"metrics": {
                "one_way_media_latency_ms": {"unit": "ms", "comparison": "lte", "observed_value": delay,
                    "budget_value": limit, "compliant": delay <= limit},
                "media_bitrate_kbps": {"unit": "kbit/s", "comparison": "gte", "observed_value": 100.-lost,
                    "budget_value": rate, "compliant": 100.-lost >= rate}}}}


def _observe(model, i, delay, lost, enabled=True, **kwargs):
    return model.observe([_media(j, delay, lost, **kwargs) for j in range(3)], time_seconds=2*i,
                         issue_forecast=enabled, nominal=lost == 0, target_clients={"0"})


def test_coherent_growth_adds_warnings_without_changing_original_or_repeating_a_route_alert():
    model = ServiceSLAForecaster(2)
    for i, d, loss in [(0, 10, 0), (1, 10, 0), (2, 80, 16)]:
        assert not _observe(model, i, d, loss, False)["warnings"]
    view = _observe(model, 3, 115, 24, limit=145)
    frozen = deepcopy(view)
    raw = [w for w in view["warnings"] if w["method"] == "koopman"]
    warnings = combine_operator_warnings(view, [dict(raw[0], method="operator")])
    assert len(warnings) == 6 and all(w["method"] == "operator" for w in warnings)
    assert {w["target_time_seconds"] for w in warnings} == {8}
    assert {w["predicted_value"] for w in warnings} == {68., 150.}
    assert {p["predicted_value"] for p in view["target_projections"] if p["target_time_seconds"] == 8} == {68., 150.}
    _observe(model, 4, 115, 24, limit=145)
    assert view == frozen


def test_operator_requires_clear_crossing_and_does_not_repeat_a_marginal_rate():
    warning = {"method": "koopman", "forecast_source": "media_pulse_koopman",
               "service": "voice", "flow_id": "x", "criterion": "media_bitrate_kbps",
               "horizon_seconds": 2, "predicted_headroom": -.05, "demand_margin_kbps": .1}
    view = {"forecast_enabled": True, "warnings": [warning]}
    assert not combine_operator_warnings(view, [])
    assert view["warnings"] == [warning]
    warning["predicted_headroom"] = -.2
    assert len(combine_operator_warnings(view, [])) == 1


def test_pulse_has_finite_rise_and_cannot_bridge_a_gap():
    m = ServiceSLAForecaster(2)
    _observe(m, 0, 10, 0, False)
    _observe(m, 1, 10, 0, False)
    v = _observe(m, 2, 90, 12, limit=150)
    assert {w["horizon_seconds"] for w in combine_operator_warnings(v, [])} == {4}
    path = [p["predicted_value"] for p in v["target_projections"] if p["criterion"] == "one_way_media_latency_ms"]
    assert path[:2] == [130., 170.] and len(path) == 10 and max(path) == 170.
    m.observe([], time_seconds=6, issue_forecast=False)
    assert combine_operator_warnings(_observe(m, 4, 140, 25), []) == []


def test_health_of_same_flow_and_group_is_required_for_a_warning():
    m = ServiceSLAForecaster(2)
    _observe(m, 0, 10, 0, False)
    _observe(m, 1, 10, 0, False)
    flows = [_media(0, 200, 30), _media(1, 10, 0), _media(2, 10, 0)]
    v = m.observe(flows, time_seconds=4, nominal=False)
    assert not combine_operator_warnings(v, [])
    assert not combine_operator_warnings(dict(v, forecast_enabled=False), [{"method":"operator"}])


def test_slow_component_only_carries_confirmed_sla_deficit_and_releases_at_long_horizon():
    from src.gnet9.forecast_window import slow_deficit

    # При сохранении 1/16 за шаг медленная компонента сохраняет 1/2.
    # У двух отсчётов общий дефицит 0,1. Его половина затухает медленно.
    assert slow_deficit(.1, .2, 6, 1/16, 1) == 0.
    assert slow_deficit(.1, .2, 6, 1/16, 2) == pytest.approx(.021875)
    assert slow_deficit(.1, .2, 6, 1/16, 100) < 1e-12
    assert slow_deficit(.4, 0., 6, .85, 10) == 0.


def test_first_loss_impulse_uses_only_three_adjacent_observations():
    from src.gnet9.forecast_window import ForecastWindow

    loss = "OBS.legitimate_loss_ratio"
    window = ForecastWindow()
    for i, fraction in enumerate((0., 0., .1)):
        window.observe([loss], [fraction], set(), i > 0)
    meta, _ = window.project([], 10, True)
    assert meta["loss_increment"] == pytest.approx(.05)
    window.observe([loss], [.15], set(), True)
    assert window.project([], 10, True)[0]["loss_increment"] == pytest.approx(.05)
    window.observe([loss], [.2], {loss}, True)
    assert "loss_increment" not in window.project([], 10, True)[0]
