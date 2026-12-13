"""Локальный прогноз через конечную очередь, шум поступлений и отбор по объекту."""

import copy
from types import SimpleNamespace

import networkx as nx
import numpy as np
import pytest

from src.gnet9.gelenbe import gelenbe_queue
from src.gnet9.local_observation import LocalObservationFilter
from src.gnet9.runtime_metrics import EDGE_METRICS, VERTEX_METRICS


def _vertex(arrival, service=70., negative=0., capacity=128):
    queue = gelenbe_queue(arrival, service, negative, capacity)
    return [arrival, negative, service, queue["busy_probability"], 0.,
            queue["mean_queue_packets"], queue["mean_system_time_ms"],
            queue["delay_variance_ms2"], 0., 0., queue["mean_queue_packets"] / 1024.]


def _setup(kind="dns", arrival=2., service=70., **options):
    graph = nx.Graph()
    graph.add_node("a", traffic_kind=kind, kendall_queue={"capacity_packets": 128})
    graph.add_node("b")
    graph.add_edge("a", "b")
    state = {"vertex_metric_names": list(VERTEX_METRICS),
             "edge_metric_names": list(EDGE_METRICS), "node_ids": ["a", "b"],
             "vertex_vectors": [_vertex(arrival, service), _vertex(0.)],
             "edge_ids": [["a", "b"]], "edge_vectors": [[1., 1., 0., 0., 1., 0., 0., 0., 0.]]}
    return state, LocalObservationFilter(state, model=SimpleNamespace(graph=graph), **options)


def test_finite_queue_observation_uses_conditional_stages_and_milliseconds():
    from src.gnet9.queue_ukf import queue_observation

    # K=1, λ=2, μ=ν=1. Занятость 1/2, единственный этап длится в среднем 500 мс.
    actual = queue_observation(np.array([2.]), 1., 1., 1, .01)
    assert actual[0] == pytest.approx([2., 1., .5, 0., 500., 250000., 0.])
    # Включены нулевой вход, почти единичная ρ и перегрузка.
    rates = np.array([0., .1, 1.99999999999, 2., 2.00001, 3., 1e6])
    for capacity in (1, 2, 128):
        actual = queue_observation(rates, 1., 1., capacity, 1. / 1024.)
        expected = np.array([_vertex(rate, 1., 1., capacity) for rate in rates])
        assert actual == pytest.approx(expected[:, [0, 2, 3, 5, 6, 7, 10]], rel=1e-8, abs=1e-10)


@pytest.mark.parametrize("kind,rate,period,expected", [
    ("dns", 2., 2, .5), ("dns", 2., 10, .1), ("voice", 50., 2, .01),
])
def test_service_noise_is_the_variance_of_wire_rate_and_couples_queue_axes(kind, rate, period, expected):
    _, bank = _setup(kind, rate, step_seconds=period)
    # Для DNS два пакета на запрос. Var(2N / Δt) / 2² = 1/Δt при N ~ Pois(Δt).
    covariance = bank.queue_filter.count_covariance[0]
    assert covariance[0, 0] == pytest.approx(expected, rel=1e-8)
    assert covariance[4, 5] > 0.
    assert np.linalg.eigvalsh(covariance).min() >= -1e-12


def test_queue_ukf_updates_joint_state_only_on_accepted_observations():
    state, bank = _setup("voice", 50., 120., step_seconds=2)
    saved = copy.deepcopy(state)
    observation = copy.deepcopy(state)
    observation["vertex_vectors"][0] = _vertex(55., 120.)
    result = bank.analyze(observation, nominal=True, step_index=1)
    vertex = result["vertices"]
    assert vertex["queue_ukf_entity_count"] == 1
    assert vertex["queue_ukf_sigma_point_count"] == 5
    assert vertex["innovation_chi_square_threshold"] == pytest.approx(26.12448, rel=1e-5)
    assert result["edges"]["innovation_chi_square_threshold"] == pytest.approx(20.515, rel=1e-4)
    assert vertex["filter_status_by_entity"][0] == 0
    posterior = bank.queue_filter.covariance.copy()
    assert np.linalg.eigvalsh(posterior).min() > 0
    assert posterior[0, 0, 1] != 0
    mean = bank.blocks["vertices"]["mean"].copy()
    assert 0 < mean[0, 0] < .1
    assert mean[0, 2] != 0.

    observation["vertex_vectors"][0] = _vertex(400., 120.)
    observation["vertex_vectors"][0][4] = .25
    observation["vertex_vectors"][0][8] = 3.
    result = bank.analyze(observation, nominal=True, step_index=2)
    assert result["vertices"]["filter_status_by_entity"][0] == 1
    assert result["vertices"]["joint_outlier_ids"] == ["a"]
    result = bank.analyze(observation, nominal=True, event_active=True, step_index=3)
    assert result["vertices"]["filter_status_by_entity"][0] == 2
    top = result["vertices"]["top_deformed_entities"][0]
    assert top["filtered_normalized_vector"][4] == .25
    assert top["filtered_normalized_vector"][8] == 3.
    bank.reset_after_forecast(result)
    np.testing.assert_array_equal(bank.queue_filter.covariance, posterior)
    np.testing.assert_array_equal(bank.blocks["vertices"]["mean"], mean)
    assert state == saved


def test_dns_no_request_is_an_ordinary_count_but_false_delay_is_not():
    state, bank = _setup(step_seconds=2, process_variance=0.)
    state["vertex_vectors"][0] = _vertex(0.)
    report = bank.analyze(state, nominal=True, step_index=1)
    assert report["vertices"]["filter_status_by_entity"][0] == 0
    assert not bank.queue_filter.covariance.any()
    state["vertex_vectors"][0] = _vertex(2.)
    state["vertex_vectors"][0][6] *= 3.
    report = bank.analyze(state, nominal=True, step_index=2)
    assert report["vertices"]["filter_status_by_entity"][0] == 1


def test_loss_and_its_derived_complement_are_counted_once():
    state, bank = _setup(step_seconds=2, process_variance=0., measurement_variance=.01)
    state["edge_vectors"][0][3:5] = [.4, .6]
    result = bank.analyze(state, nominal=True)
    assert result["edges"]["hausdorff_mahalanobis_to_t0"] == pytest.approx(4.)
    assert result["edges"]["top_deformed_entities"][0]["filtered_normalized_vector"][4] == -.4


def test_reference_is_not_a_poisson_draw_or_a_drift_in_queue_statistics():
    state, bank = _setup(step_seconds=2)
    initial = bank.analyze(state, nominal=True, step_index=0)["vertices"]
    assert initial["top_deformed_entities"] == []
    assert initial["innovation_chi_square_by_entity"] == [0., 0.]
    assert initial["filtered_normalized_rms"] == 0.
    assert not bank.queue_filter.covariance.any()


def test_missing_edge_jitter_is_not_a_zero_measurement_and_changes_rank():
    state, _ = _setup()
    graph = nx.Graph()
    graph.add_edge("a", "b")
    graph.add_edge("c", "a")
    state["edge_ids"].insert(0, ["c", "a"])
    state["edge_vectors"].insert(0, state["edge_vectors"][0].copy())
    state["edge_jitter_available"] = [True, False]
    bank = LocalObservationFilter(state, model=SimpleNamespace(graph=graph),
                                  process_variance=0., measurement_variance=1.)
    for row in state["edge_vectors"]:
        row[2] = 100.   # Для ребра a-b это значение отсутствующего поля.
        row[6] = 4.4   # 19,36 больше порога при 4 степенях, меньше при 5.
    report = bank.analyze(state, nominal=True, step_index=1)["edges"]
    assert report["entity_ids"] == (("a", "b"), ("a", "c"))
    assert report["innovation_dimension_by_entity"] == [4, 5]
    assert report["innovation_chi_square_threshold_by_entity"] == pytest.approx([18.467, 20.515], abs=.001)
    assert report["innovation_chi_square_by_entity"] == pytest.approx([19.36, 10019.36])
    assert report["filter_status_by_entity"] == [1, 1]


def test_five_projected_points_reproduce_analytic_nonlinear_moment():
    # При K=1, ν=0 занятость равна λ/(λ+μ). Эталон λ=μ=1.
    # При Q=1/8 точки λ±0,5 и μ±0,5 дают 3/5, 1/3, 2/5, 2/3.
    # Зависимость времени от μ даёт 1000, 1000, 2000/3 и 2000 мс,
    # среднее 3500/3 мс. Время в центре равно 1000 мс.
    state, _ = _setup()
    graph = nx.Graph()
    graph.add_node("a", traffic_kind="voice", kendall_queue={"capacity_packets": 1})
    graph.add_edge("a", "b")
    state["vertex_vectors"][0] = _vertex(1., 1., capacity=1)
    bank = LocalObservationFilter(state, model=SimpleNamespace(graph=graph), process_variance=.125)
    queue = bank.queue_filter
    block = bank.blocks["vertices"]
    prediction = queue.predict(np.zeros_like(block["reference"]), .125, .01)
    forecast = -prediction.innovation[0] - queue.bias[0]
    assert forecast[4] == pytest.approx(1. / 6.)
    assert prediction.cross_covariance[0, 0, 4] == pytest.approx(0.)
    assert prediction.cross_covariance[0, 1, 4] == pytest.approx(-1. / 6.)


@pytest.mark.parametrize("process", [.5, 1.])
def test_large_process_noise_keeps_service_positive_at_all_sigma_points(process):
    state, bank = _setup("voice", 50., 120., step_seconds=2,
                         process_variance=process, measurement_variance=.5)
    state["vertex_vectors"][0] = _vertex(55., 120.)
    for step in range(1, 4):
        vertex = bank.analyze(state, nominal=True, step_index=step)["vertices"]
        assert np.isfinite(vertex["innovation_chi_square_by_entity"]).all()
        assert np.isfinite(bank.queue_filter.covariance).all()
