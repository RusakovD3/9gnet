import numpy as np
import pytest


def test_window_operator_learns_cross_axis_without_using_any_future_samples():
    from src.gnet9.forecast_window import coupled_operator, window_length
    assert window_length([{"technique_id": "T1041"}]) == 10
    assert window_length([{"technique_id": None, "sensor_signature_kind": "brute_force"}]) == 10
    assert window_length([{"technique_id": "T1041"}, {"technique_id": "T1499.001"}]) == 4
    x = np.eye(3)
    y = np.roll(x * .5, 1, axis=1)
    pairs = [(i, u, v) for i, (u, v) in enumerate(zip(x, y), 1)]
    operator = coupled_operator(pairs)
    assert operator @ x[0] == pytest.approx([0., .5 / 1.0001, 0.])
    assert np.linalg.norm(coupled_operator([(i, u, 4*v) for i,u,v in pairs]), 2) <= .99500001


def test_nearest_quality_step_holds_abrupt_level_and_uses_only_previous_clean_pairs():
    from src.gnet9.koopman import KoopmanOnlineAnalyzer
    from src.gnet9.topology_builder import GNetBaselineBuilder
    model = GNetBaselineBuilder().build()
    gold = "OBS.gold_sla_compliance_ratio"
    names = [gold, "L1.traffic_intensity_rho.mean", "OBS.normal_arrival_rate_pps", "EDGE.utilization.mean"]
    state = {"metric_names": names, "vector": [1., .1, 150., .1]}
    analyzer = KoopmanOnlineAnalyzer.from_t0(model, state, step_seconds=2)
    signal = {"signature_observations": [{"sensor_node_id": "C1", "signals": {"syn_backlog_growth_ratio": .9}}]}
    for i in range(8):
        result = analyzer.analyze_step(model, dict(state, vector=[.5 if i == 7 else 1.,
            .1 + .01*i, 150. + i, .1 + .003*i]), attack_state=signal if i >= 6 else {},
            step_index=i, time_seconds=2*i)
    report = result["incident_forecast"]
    assert report["window"]["training_end_steps"] == [3, 4, 5]
    assert report["window"]["observations"] == 4
    assert report["horizons"][0]["metrics"][gold] == pytest.approx(.5)
    # При скачке медиана ряда ещё в норме. Вес последнего уровня — 2/3,
    # оставшаяся треть — исходный прогноз с затухающим импульсом.
    expected = (2 * .5 + (1. - .925 * .85)) / 3.
    assert report["horizons"][1]["metrics"][gold] == pytest.approx(expected)
    assert .5 < report["horizons"][-1]["metrics"][gold] < 1.
    # За пределом окна исходный импульс переносится один раз, далее K=0,85.
    assert report["horizons"][-1]["metrics"][gold] == pytest.approx(1. - .925 * .85**9)
    assert report["window"]["coupled_spectral_radius"] <= .99500001


def test_eligible_onsets_exclude_same_step_and_expired_issuance():
    from src.gnet9.service_forecast import _score_window
    views = [{"time_seconds": t, "step_seconds": 2, "services": {"dns": {"assessed_flows": 1}},
              "onsets": [{"service": "dns", "flow_id": str(t), "criterion": "loss"}],
              "warnings": [], "measurement_gaps": [], "forecast_enabled": t == 2} for t in (2, 4, 6)]
    result, _ = _score_window(views, "operator", 2)
    assert result["onsets"] == 3 and result["onsets_in_issued_windows"] == 1
    assert result["recall_in_issued_windows"] == 0.
