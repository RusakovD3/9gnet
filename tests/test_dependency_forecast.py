"""Причинный перенос давления на разные ветви одной услуги."""
from copy import deepcopy

import pytest

from src.gnet9.dependency_forecast import DependencyForecast, pressure_path
from src.gnet9.service_forecast import ServiceSLAForecaster
from src.gnet9.routing import FixedTopologyRoutes
from src.gnet9.topology_builder import GNetBaselineBuilder


MODEL = GNetBaselineBuilder().build()


ROUTES = FixedTopologyRoutes(MODEL)


def test_pressure_path_distinguishes_superposition_from_a_single_pulse():
    # Рост потерь 0 → 10 → 21 %, дополнительный фронт развивается
    # одновременно с ростом показания 0 → 0,4 → 0,6.
    first, second = pressure_path(0., .10, .21, 0., .4, .6)
    assert first == pytest.approx(.29)
    assert second == pytest.approx(.32)
    assert pressure_path(0., .1, .15, 0., .4, .6) == pytest.approx((.2, .2))
    assert pressure_path(0., .1, .15, 0., .4, .4) is None


def _flows(t, loss):
    rows = []
    service = next(s for s in MODEL.services if s.service_id == "SVC_VOICE")
    for client, attrs in MODEL.graph.nodes(data=True):
        if attrs.get("level") != "L1" or attrs.get("codec_profile_id") != service.codec_profile_id:
            continue
        path = ROUTES.path(service.server_id, client)
        rows.append({"traffic_kind": "voice", "client_node": client, "sla_grade": "gold",
                     "server_node": service.server_id, "service_node": service.service_id, "route": path,
                     "arrival_process": "poisson" if t else "expected_reference",
                     "interval_seconds": 2, "packet_count": 100, "payload_bytes": 25000,
                     "wire_bytes": 26000, "observed_dropped_packets": loss,
                     "transport_queue": {"utilization_rho": 2.},
                     "slo_evaluation": {"metrics": {"media_bitrate_kbps": {
                         "unit": "kbit/s", "comparison": "gte", "observed_value": 100.-loss,
                         "budget_value": 70., "compliant": loss <= 30}}}})
    return rows


def _step(model, t, loss, pressure, *, enabled=False, select=lambda f: True):
    flows = [f for f in _flows(t, loss) if select(f)]
    sensors = [{"sensor_node_id": "SRV_MEDIA", "signals": {"traffic_acceleration_ratio": pressure}}]
    view = model.observe(flows, sensor_observations=sensors, time_seconds=t, issue_forecast=enabled)
    return model.operator_warnings(view, [])


def test_dependency_forecast_stops_at_a_gap_and_uses_the_first_strict_crossing():
    model = ServiceSLAForecaster(2, dependency=DependencyForecast(MODEL))
    assert not _step(model, 0, 0, 0.)
    assert not _step(model, 2, 10, .4)
    issued = _step(model, 4, 21, .6, enabled=True)
    assert len(issued) == 80
    assert {w["target_time_seconds"] for w in issued} == {8}
    assert issued[0]["predicted_value"] == pytest.approx(68.)
    frozen = deepcopy(issued)
    model.observe([], time_seconds=6, issue_forecast=False)
    assert not _step(model, 8, 24, .8, enabled=True)
    assert issued == frozen
    assert not _step(model, 10, 0, 0., enabled=True)


def test_single_access_or_already_failed_flows_do_not_create_service_wide_alarms():
    for loss, select in [(21, lambda f: "OLT1" in f["route"]), (34, lambda f: True)]:
        model = ServiceSLAForecaster(2, dependency=DependencyForecast(MODEL))
        _step(model, 0, 0, 0.)
        _step(model, 2, 10, .4)
        assert not _step(model, 4, loss, .6, enabled=True, select=select)

@pytest.mark.parametrize("change", ["server", "client", "port", "line", "feeder", "logical", "zone", "arbiter", "site"])
def test_missing_or_shared_evidence_does_not_confirm_independent_growth(change):
    # Меняем только копию модели или локальные показания.
    from dataclasses import replace
    from types import SimpleNamespace

    graph = MODEL.graph.copy()
    rows = _flows(0, 0)
    if change == "port":
        for row in rows:
            graph.nodes[row["route"][1]].pop("tensor", None)
    if change == "line":
        # На каждом из двух выходов сервера несколько потоков по 0,104 Мбит/с.
        # Ограничение линии 1 Мбит/с превышает только их сумма.
        for edge in {tuple(r["route"][:2]) for r in rows}:
            link = graph.edges[edge]
            tensor = deepcopy(link["l3_tensor"])
            tensor.data[tensor.metric_names.index("line_rate_mbps")] = 1.
            link["l3_tensor"] = tensor
    if change == "logical":
        for row in rows:
            graph.nodes[row["route"][1]].pop("l5_tensor", None)
    if change == "arbiter":
        graph.nodes["ARB"].pop("tensor")
    model = DependencyForecast(SimpleNamespace(graph=graph, services=MODEL.services))
    model.observe(rows, [], time_seconds=0, issue_forecast=False)
    if change in ("feeder", "zone", "site"):
        model.paths = {c: replace(b, **{change: "shared"}) for c, b in model.paths.items()}
    for t, lost, s in [(2, 10, .4), (4, 21, .6)]:
        rows = _flows(t, lost)
        for f in rows:
            if change == "server":
                f["server_node"] = "SRV_DATA"
            if change == "client":
                f["sla_grade"] = "bronze"
        sensors = [{"sensor_node_id": "SRV_MEDIA", "signals": {"traffic_acceleration_ratio": s}}]
        assert not model.observe(rows, sensors, time_seconds=t, issue_forecast=t == 4)


def test_same_observations_give_the_same_twenty_second_curve_regardless_of_hidden_event_fields():
    curves = []
    for tag in ("unknown", "other"):
        model = ServiceSLAForecaster(2, dependency=DependencyForecast(MODEL))
        _step(model, 0, 0, 0.)
        _step(model, 2, 10, .4)
        flows = _flows(4, 21)
        for f in flows:
            f.update(attack_ids=[tag], attack_impacted=tag == "other")
        sensor = {"sensor_node_id": "SRV_MEDIA", "signals": {"traffic_acceleration_ratio": .6}, "event_id": tag}
        view = model.observe(flows, sensor_observations=[sensor], time_seconds=4, nominal=False,
                             target_clients={flows[0]["client_node"]})
        curves.append(view["target_projections"])
    assert curves[0] == curves[1]
    assert [w["target_time_seconds"] for w in curves[0]] == list(range(6, 25, 2))
    assert [w["predicted_value"] for w in curves[0]] == pytest.approx([71.] + [68.] * 9)


def test_single_wave_keeps_the_local_bitrate_prediction():
    model = DependencyForecast(MODEL)
    for t, lost, s in [(0, 0, 0.), (2, 10, .4), (4, 15, .6)]:
        sensor = {"sensor_node_id": "SRV_MEDIA", "signals": {"traffic_acceleration_ratio": s}}
        assert not model.observe(_flows(t, lost), [sensor], time_seconds=t, issue_forecast=t == 4)


@pytest.mark.parametrize("base", [.4, .5])
def test_dns_forecast_uses_only_timeout_counts_and_rising_pressure_and_stops_on_plateau(base):
    from math import exp
    from src.gnet9.dependency_forecast import DNS

    service = next(s for s in MODEL.services if s.service_id == "SVC_DNS")
    model = DependencyForecast(MODEL)
    for t, pressure in [(0, 0.), (2, base), (4, 1.5 * base), (6, 1.5 * base), (8, 1.5 * base)]:
        rows = []
        for client, attrs in MODEL.graph.nodes(data=True):
            if attrs.get("level") != "L1" or attrs.get("codec_profile_id") != service.codec_profile_id:
                continue
            lost = int(t > 0 and len(rows) % 2 == 0)
            rows.append({"traffic_kind": "dns", "client_node": client, "service_node": service.service_id,
                         "server_node": service.server_id, "route": ROUTES.path(client, service.server_id),
                         "arrival_process": "poisson" if t else "expected_reference",
                         "interval_seconds": 2, "wire_bytes": 1000, "dns_queries": 4, "dns_timeout_count": lost,
                         "slo_evaluation": {"metrics": {DNS: {"unit": "%", "comparison": "lte",
                             "observed_value": 25. * lost, "budget_value": .5, "compliant": not lost}}}})
        sensor = {"sensor_node_id": service.server_id, "signals": {"dns_query_pressure_ratio": pressure}}
        model.observe(rows, [sensor], time_seconds=t, issue_forecast=t >= 4)
        if t == 4:
            warnings = model.refine_route([])
            assert len(warnings) == 40
            w = warnings[0]
            assert w["horizon_seconds"] == 4
            # 40 тайм-аутов из 320 запросов, рост давления в 4/3 раза.
            # Даже при насыщении датчика исходный риск за один шаг меньше половины.
            assert w["predicted_value"] == pytest.approx(100 / 6)
            assert w["estimated_probability_at_least_one_timeout"] == pytest.approx(1 - exp(-4/3))
            earlier = dict(w, horizon_seconds=2, target_time_seconds=6)
            assert model.refine_route([earlier])[0] == earlier
        if t == 8:
            assert model.refine_route([dict(earlier, issue_time_seconds=8, target_time_seconds=10)]) == []
