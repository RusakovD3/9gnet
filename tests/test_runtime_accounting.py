"""Баланс очередей и однократный учёт сквозных потерь на малом графе."""

from copy import deepcopy
from types import SimpleNamespace

import networkx as nx
import pytest

from src.gnet9.gelenbe import gelenbe_queue
from src.gnet9.packet_simulator import _traffic_summary
from src.gnet9.runtime_metrics import EDGE_METRICS, VERTEX_METRICS, network_runtime_metrics
from src.gnet9.transport_queue import apply_transport_queues
from src.gnet9.source_origin import read_port_counts


def _model():
    graph = nx.Graph()
    graph.add_node("server", level="L0", role="service-server", runtime={"cpu_util_percent": 18.0})
    graph.add_node("router", level="L2", cpu_load_percent=10.0)
    graph.add_node("client", level="L1", kendall_queue={
        "service_rate_pps": 100.0, "utilization_rho": 0.5, "capacity_packets": 128,
    })
    graph.add_edge("server", "router", capacity_mbps=10.0, latency_ms=1.0)
    graph.add_edge("router", "client", capacity_mbps=10.0, latency_ms=2.0)
    return SimpleNamespace(graph=graph)


def _flow(**changes):
    result = dict(client_node="client", service_node="server",
                  route=["server", "router", "client"], packet_count=100,
                  payload_bytes=80000, wire_bytes=100000, interval_seconds=2,
                  observed_dropped_packets=10, traffic_kind="ftp", transport="TCP",
                  one_way_latency_ms=10.0, rtt_ms=20.0,
                  normal_service_reference_packet_rate_pps=50.0)
    result.update(changes)
    return result


@pytest.mark.parametrize("detail", ["flows", "summary"])
def test_port_counts_depend_only_on_direction_and_packets(detail):
    a = _flow()
    b = _flow(route=list(reversed(a["route"])), packet_count=17)
    expected = {("server", "router"): 100, ("router", "client"): 100,
                ("client", "router"): 17, ("router", "server"): 17}
    for marked in (False, True):
        a.update(is_attack_traffic=marked, traffic_kind="syn_flood" if marked else "ftp")
        assert read_port_counts(network_runtime_metrics(_model(), [a, b], detail=detail)) == expected


@pytest.mark.parametrize("detail", ["flows", "summary"])
def test_external_sensor_counts_every_crossing_regardless_of_labels(detail):
    model = _model()
    model.graph.nodes["router"]["external_port_id"] = "port-7"
    local = _flow(route=["router", "client"], scenario_origin="external")
    transit = _flow(route=["router", "client"], wire_route=["port-7", "router", "client"],
                    scenario_origin="router_local", ack_segments=17)
    for flows, rx, tx in [([local], 0, 0), ([local, transit, transit], 166, 34)]:
        counts = read_port_counts(network_runtime_metrics(model, flows, detail=detail))
        assert counts.get(("port-7", "router")) == rx
        assert counts.get(("router", "port-7")) == tx
        assert counts["router", "client"] == 100 + rx


@pytest.mark.parametrize("detail", ["flows", "summary"])
def test_external_rx_destination_follows_each_packet_direction(detail):
    model = _model()
    model.graph.nodes["router"]["external_port_id"] = "wan"
    incoming = _flow(route=["router", "client"], wire_route=["wan", "router", "client"],
                     scenario_target="server", ack_segments=17)
    outgoing = _flow(route=["server", "router"], wire_route=["server", "router", "wan"],
                     scenario_target="client", ack_segments=12)
    local = _flow(route=["router", "client"], scenario_origin="external")
    port, = network_runtime_metrics(model, [incoming, outgoing, local], detail=detail)["external_ports"]
    assert port["port_packets"] == [95, 105]
    assert port.get("rx_packets_by_destination") == {"client": 83, "server": 12}


@pytest.mark.parametrize(("fields", "forward", "reverse"), [
    (dict(packet_count=15, data_segments=8, ack_segments=4, handshake_packets=3), 9, 6),
    (dict(packet_count=10, dns_queries=5, dns_responses=5), 5, 5),
])
def test_port_counts_include_return_traffic(fields, forward, reverse):
    counts = read_port_counts(network_runtime_metrics(_model(), [_flow(**fields)]))
    assert counts["router", "client"] == counts["server", "router"] == forward
    assert counts["router", "server"] == counts["client", "router"] == reverse


def test_gelenbe_two_place_known_delay_variance_and_flow_balance():
    # λ=μ+ν и K=2 дают p0=p1=p2=1/3. Допущенный пакет проходит
    # один или два экспоненциальных этапа по 0,5 с: E[T]=0,75 с,
    # Var(T)=(1,5+0,25)/4=0,4375 с².
    result = gelenbe_queue(2, 1, 1, 2)
    assert result["blocking_probability"] == pytest.approx(1 / 3)
    assert result["mean_system_packets"] == pytest.approx(1)
    assert result["mean_queue_packets"] == pytest.approx(1 / 3)
    assert result["mean_system_time_ms"] == pytest.approx(750)
    assert result["delay_variance_ms2"] == pytest.approx(437500)
    assert result["jitter_ms"] ** 2 == pytest.approx(437500)
    assert result["served_rate_pps"] + result["destroyed_rate_pps"] + result["overflow_rate_pps"] == pytest.approx(2)
    # Закон Литтла: L = λ_доп × E[T].
    assert result["effective_arrival_rate_pps"] * result["mean_system_time_ms"] / 1000 == pytest.approx(1)


def test_gelenbe_delay_survives_underflow_of_nonfull_state_probability():
    # Почти всегда заняты все 128 мест. Редкий допущенный пакет всё равно
    # должен пройти 128 этапов со средней длительностью 1/μ каждый.
    result = gelenbe_queue(1e300, 1e-30, 0, 128)
    assert result["mean_system_time_ms"] == pytest.approx(128e33)
    assert result["delay_variance_ms2"] == pytest.approx(128e66)


def test_gelenbe_preserves_rare_but_representable_overflow():
    # При ρ = 1/2 сумма весов состояний равна 2 − 2^(-128).
    result = gelenbe_queue(1.0, 2.0, 0.0, 128)
    expected = 1 / (2 ** 129 - 1)
    assert result["overflow_rate_pps"] == pytest.approx(expected, rel=1e-12, abs=0)


def test_gelenbe_high_service_rate_keeps_representable_jitter():
    # K=1: время обслуживания экспоненциально, его СКО равно среднему.
    result = gelenbe_queue(1e156, 1e156, 0.0, 1)
    assert result["jitter_ms"] == pytest.approx(1e-153, rel=1e-12, abs=0)
    assert result["delay_variance_ms2"] == pytest.approx(1e-306, rel=1e-12, abs=0)


@pytest.mark.parametrize("reverse_route", [False, True])
def test_end_to_end_packet_losses_have_one_explicit_accounting_owner(reverse_route):
    model = _model()
    reference = deepcopy(nx.node_link_data(model.graph))
    flow = _flow(transport_queue={"service_rate_pps": 100.0, "negative_arrival_rate_pps": 25.0})
    if reverse_route:
        flow["route"] = list(reversed(flow["route"]))
    state = network_runtime_metrics(model, [flow], detail="flows")
    nodes = {node["id"]: node for node in state["nodes"]}
    edges = {frozenset((edge["source"], edge["target"])): edge for edge in state["edges"]}
    assert sum(node["observed_dropped_packets"] for node in nodes.values()) == 10
    assert sum(edge["observed_flow_drops"] for edge in edges.values()) == 10
    assert nodes["client"]["metrics"]["negative_arrival_rate_pps"] == 25
    assert nodes["router"]["metrics"]["negative_arrival_rate_pps"] == 0
    assert nodes["server"]["metrics"]["negative_arrival_rate_pps"] == 0
    assert nodes["router"]["exposed_end_to_end_flow_drops"] == 10
    assert edges[frozenset(("router", "client"))]["metrics"]["file_drop_fraction"] == 0.1
    assert edges[frozenset(("server", "router"))]["metrics"]["file_drop_fraction"] == 0
    assert "not_physical_loss" in state["loss_accounting_semantics"]
    assert tuple(nodes["client"]["metrics"]) == VERTEX_METRICS
    assert all(tuple(edge["metrics"]) == EDGE_METRICS for edge in edges.values())
    assert nx.node_link_data(model.graph) == reference


def test_attack_arrivals_remain_positive_competing_load_in_both_export_formats():
    model = _model()
    attack = _flow(client_node="server", route=["server", "router"],
                   service_node="router", is_attack_traffic=True, traffic_kind="dos",
                   packet_count=10, wire_bytes=10000, observed_dropped_packets=4)
    detailed = network_runtime_metrics(model, [attack], detail="flows")
    nodes = {node["id"]: node for node in detailed["nodes"]}
    assert nodes["router"]["attack_arrival_rate_pps"] == 5
    assert nodes["router"]["metrics"]["normal_arrival_rate_pps"] == 0
    assert nodes["router"]["metrics"]["negative_arrival_rate_pps"] == 0
    assert nodes["router"]["gelenbe_queue"]["arrival_rate_pps"] == 5
    compact = network_runtime_metrics(model, [attack])
    index = compact["node_ids"].index("router")
    assert compact["node_attack_arrival_rates_pps"][index] == 5
    assert sum(compact["edge_observed_flow_drops"]) == 4


def test_extra_ratios_keep_distinct_denominators_and_missing_values():
    model = _model()
    empty = network_runtime_metrics(model, [])
    assert empty["edge_syn_to_ack_ratios"] == [None, None]
    assert empty["edge_drop_fractions"] == [None, None]
    # 1 завершённое рукопожатие, ещё 3 SYN, 7 подтверждений данных.
    flow = _flow(handshake_packets=3, syn_packets=3, ack_segments=7)
    state = network_runtime_metrics(model, [flow])
    assert state["edge_syn_to_ack_ratios"] == [.5, .5]
    assert sorted(state["edge_drop_fractions"]) == [0., .1]
    assert all(v[EDGE_METRICS.index("syn_ack_fraction")] == .01 for v in state["edge_vectors"])
    assert state["node_jitter_ms"] == pytest.approx(
        [v[VERTEX_METRICS.index("delay_variance_ms2")] ** .5 for v in state["vertex_vectors"]])


def test_link_load_above_capacity_remains_offered_in_both_exports():
    model = _model()
    flow = _flow(wire_bytes=3_750_000, packet_count=2500, observed_dropped_packets=1250,
                 observed_retransmissions=0, application="ftp")
    # За 2 с предложено 30 Мбит. Половина пакетов потеряна на маршруте.
    summary = _traffic_summary([flow], model)
    assert summary["delivered_rate_mbps"] == 7.5
    assert len(summary["observed_links"]) == 2
    for row in summary["observed_links"]:
        assert (row["rate_mbps"], row["capacity_mbps"], row["utilization_percent"]) == (15, 10, 150)
    detailed = network_runtime_metrics(model, [flow], detail="flows")
    compact = network_runtime_metrics(model, [flow])
    assert len(detailed["edges"]) == len(compact["edge_vectors"]) == 2
    for i, edge in enumerate(detailed["edges"]):
        values = dict(zip(compact["edge_metric_names"], compact["edge_vectors"][i]))
        assert values == edge["metrics"]
        assert values["speed_mbps"] == 15
        assert values["utilization_ratio"] == 1.5
    for state in (detailed, compact):
        assert "offered" in state["edge_metric_semantics"]["speed_mbps"]
        assert "offered" in state["edge_metric_semantics"]["utilization_ratio"]
        assert state["edge_metric_semantics"]["speed_mbps"] == summary["observed_link_rate_semantics"]


def test_transport_attack_delay_is_credited_once_across_queue_and_recovery():
    model = _model()
    flow = _flow(observed_dropped_packets=20, attack_ids=["dos"],
                 attack_latency_penalty_ms=20.0, one_way_latency_ms=30.0, rtt_ms=60.0)
    attack = dict(attack_id="dos", packet_count=1000, interval_seconds=2)
    apply_transport_queues(model, [flow], [attack])
    queue = flow["transport_queue"]
    assert queue["queue_delay_increment_ms"] > 20
    # В исходных 30 мс уже 20 мс воздействия. Общая задержка равна
    # 10 мс пути + максимуму(20 мс, очередь + восстановление).
    expected = 10 + max(20, queue["queue_delay_increment_ms"] + 1000 * queue["tcp_recovery_seconds"])
    assert flow["one_way_latency_ms"] == pytest.approx(expected, abs=2e-4)
    assert queue["tcp_additional_delivery_delay_ms"] == pytest.approx(1000 * queue["tcp_recovery_seconds"])
    assert flow["observed_dropped_packets"] == queue["observed_dropped_packets"] == 20
    assert queue["attack_arrival_rate_pps"] == 500
    assert queue["normal_arrival_rate_pps"] == 50


def test_unrouted_flows_do_not_absorb_a_share_of_competing_attack_load():
    model = _model()
    active = _flow(attack_ids=["dos"])
    isolated = _flow(attack_ids=["dos"], isolated=True)
    attack = dict(attack_id="dos", packet_count=1000, interval_seconds=2)
    apply_transport_queues(model, [active, isolated], [attack])
    assert active["transport_queue"]["attack_arrival_rate_pps"] == 500
    assert "transport_queue" not in isolated


def test_cpu_and_buffer_metrics_are_queue_estimates_with_explicit_units():
    model = _model()
    state = network_runtime_metrics(model, [_flow()], detail="flows")
    for node in state["nodes"]:
        metrics = node["metrics"]
        assert 0 <= metrics["cpu_load_percent"] <= 100
        # Один пакет 1000 байт; память — средняя ожидающая очередь,
        # не вся оперативная память и не паспортная ёмкость буфера.
        assert metrics["buffer_memory_mib"] == pytest.approx(metrics["mean_queue_packets"] * 1000 / 1024 ** 2)
        assert node["gelenbe_queue"]["jitter_ms"] ** 2 == pytest.approx(metrics["delay_variance_ms2"])
    compact = network_runtime_metrics(model, [_flow()])
    assert "not_measured_ram" in compact["metric_origins"]["buffer_memory_mib"]
    assert compact["vertex_units"][7] == "ms2"
    assert compact["edge_units"][2] == "ms"


def test_server_queue_uses_only_physical_interfaces():
    model = _model()
    flow = _flow()
    def server_metrics():
        state = network_runtime_metrics(model, [flow], detail="flows")
        return next(n["metrics"] for n in state["nodes"] if n["id"] == "server")

    original = server_metrics()
    model.graph.add_node("service", level="L0", role="service")
    model.graph.add_edge("server", "service", capacity_mbps=100_000.0,
                         medium="logical-service-binding")
    attached = server_metrics()
    # Один физический порт 10 Мбит/с и 1000 байт на пакет.
    assert attached["service_rate_pps"] == pytest.approx(1250.0)
    assert attached == original


@pytest.mark.parametrize("seconds", [1, 2, 10])
def test_tcp_goodput_matches_delivered_bytes_at_every_window_length(seconds):
    flow = _flow(packet_count=100 * seconds, payload_bytes=100000 * seconds,
                 interval_seconds=seconds, observed_dropped_packets=50 * seconds,
                 rtt_ms=1000.)
    apply_transport_queues(_model(), [flow])
    # За секунду доставляется 50 000 байт. Ожидание повтора одного пакета — 1 с.
    assert flow["goodput_mbps"] == pytest.approx(0.4)
    assert flow["transport_queue"]["tcp_recovery_seconds"] == pytest.approx(1.0)

def test_stationary_loss_during_short_burst_has_transient_bias():
    # K=1, initially empty, λ=μ=1/s. P(full,t)=(1-exp(-2t))/2.
    # An arrival during the first second sees mean P(full)=.5-(1-exp(-2))/4.
    import math
    stationary = gelenbe_queue(1., 1., 0., 1)
    first_second = .5 - (1. - math.exp(-2.)) / 4.
    assert stationary["blocking_probability"] - first_second == pytest.approx(.21616618)
    assert stationary["served_rate_pps"] + stationary["overflow_rate_pps"] == pytest.approx(1.)
