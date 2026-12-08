"""Порядок выпуска и известная траектория инцидента."""

from copy import deepcopy

import pytest

from src.gnet9.koopman import KoopmanOnlineAnalyzer
from src.gnet9.incident_forecast import geometric_alarm, measured_signatures
from src.gnet9.dynamics import DynamicsConfig, simulate_stationary_dynamics
from src.gnet9.topology_builder import GNetBaselineBuilder


def test_missing_sla_counter_cannot_create_an_outage_in_forecast_game_or_report():
    from src.gnet9.arbitrator import build_state_vector, evaluate_defense_game
    from src.gnet9.run_report import evaluate_consequences

    model = GNetBaselineBuilder().build()
    silver = "OBS.silver_delivery_ratio"
    gold = "OBS.gold_sla_compliance_ratio"
    sig = [{"sensor_node_id": "C1", "signals": {"syn_backlog_growth_ratio": .8}}]
    def frame(step, passed, signal=False):
        tiers = [{"sla_grade": grade, "flow_count": 10.0, "sla_compliant_flow_count": 10}
                 for grade in ("gold", "silver", "bronze")]
        if passed is None:
            tiers[1].pop("sla_compliant_flow_count")
        else:
            tiers[1]["sla_compliant_flow_count"] = passed
        attacks = {"sla_restoration": {"tiers": tiers}, "signature_observations": sig if signal else []}
        vector = build_state_vector({}, observation={"attacks": attacks})
        return {"step_index": step, "time_seconds": step * 2, "attacks": attacks, "state_vector": vector}

    frames = [frame(0, 10), frame(1, None), frame(2, 10), frame(3, None, True), frame(4, None, True),
              frame(5, 10), frame(6, None, True), frame(7, 5, True), frame(8, 11)]
    analyzer = KoopmanOnlineAnalyzer.from_t0(model, frames[0]["state_vector"], step_seconds=2)
    for f in frames:
        analysis = analyzer.analyze_step(model, f["state_vector"], attack_state=f["attacks"],
                                         step_index=f["step_index"], time_seconds=f["time_seconds"])
        f["analysis"] = analysis
        f["incident_forecast"] = analysis["incident_forecast"]
    missing = frames[4]["incident_forecast"]
    assert silver in frames[4]["state_vector"]["unavailable_metric_names"]
    assert all(silver not in p[key] for p in missing["horizons"] for key in ("metrics", "sustained_metrics", "unforced_metrics"))
    assert missing["consequence_pressure"] == 0.
    for step in (1, 2):
        assert not frames[step]["analysis"]["nominal_training"]["transition_accepted"]
        assert frames[step]["analysis"]["lyapunov_delta"] == 0.
    game = evaluate_defense_game(model, target_ids=["C1"], threat_pressure=0., matrix_koopman_pressure=0.,
                                 sla_tiers=frames[4]["attacks"]["sla_restoration"]["tiers"],
                                 forecast_horizons=missing["horizons"])
    assert game["sla_priority"]["by_grade"]["silver"]["deficit"] is None
    restored = frames[7]["incident_forecast"]["horizons"][0]
    assert restored["metrics"][silver] == restored["unforced_metrics"][silver] == pytest.approx(1. - .5 * .85)
    assert frames[7]["analysis"]["lyapunov_delta"] == 0.
    score = evaluate_consequences(frames)
    assert silver not in score["records"][-1]["horizons"][0]["observed_metrics"]
    assert gold in score["records"][-1]["horizons"][0]["observed_metrics"]
    current = frame(0, 10)["attacks"]
    current["sla_restoration"]["tiers"][0]["sla_compliant_flow_count"] = 7.
    state = build_state_vector({}, observation={"attacks": current})
    assert dict(zip(state["metric_names"], state["vector"]))[gold] == .7
    current["gold_sla_compliance_ratio"] = .99
    state = build_state_vector({}, observation={"attacks": current})
    assert dict(zip(state["metric_names"], state["vector"]))[gold] == .7
    old_state = {"metric_names": [gold], "vector": [1.]}
    recorded = [{"step_index": n, "time_seconds": n, "state_vector": old_state, "attacks": current} for n in (1, 2)]
    recorded[0]["incident_forecast"] = {"status": "issued", "issued_step": 1, "issued_time_seconds": 1,
        "horizons": [{"horizon_seconds": 1, "target_step": 2, "target_time_seconds": 2, "metrics": {gold: .7}}]}
    assert evaluate_consequences(recorded)["by_horizon_seconds"]["1"]["metrics"][gold]["mae"] == 0.


@pytest.mark.parametrize("period", [1, 2, 5, 10])
def test_free_recovery_after_twenty_seconds_is_independent_of_sample_period(period):
    model = GNetBaselineBuilder().build()
    initial = {"metric_names": ["OBS.legitimate_loss_ratio"], "vector": [0.]}
    analyzer = KoopmanOnlineAnalyzer.from_t0(model, initial, step_seconds=period)
    event = {"signature_observations": [{"sensor_node_id": "C1", "signals": {"syn_backlog_growth_ratio": .8}}]}
    for i in range(3):
        result = analyzer.analyze_step(model, {**initial, "vector": [0.4 if i else 0.]},
                                       attack_state=event if i else {}, step_index=i, time_seconds=i*period)
    last = result["incident_forecast"]["horizons"][-1]
    assert last["horizon_seconds"] == 20
    # Десять интервалов по 2 с оставляют 0,85^10 от исходного отклонения.
    assert last["unforced_metrics"]["OBS.legitimate_loss_ratio"] == pytest.approx(.4 * .85**10)


def test_target_forecast_preserves_measured_level_and_handles_missing_telemetry():
    model = GNetBaselineBuilder().build()
    metric = "OBS.maximum_target_utilization_percent"
    initial = {"metric_names": [metric], "vector": [0.]}
    unrelated = {"target_id": "C2", "estimated_resource_utilization_percent": 99.}
    measured = {"target_id": "C1", "estimated_resource_utilization_percent": 75.}
    for fields, has_target in (({"target_observations": [measured, unrelated]}, True),
                               ({"target_observations": [unrelated]}, False),
                               ({"target_observations": [measured, None]}, False),
                               ({"target_observations": None}, False),
                               ({"target_observations": []}, False), ({}, False)):
        analyzer = KoopmanOnlineAnalyzer.from_t0(model, initial, step_seconds=5)
        signal = {"signature_observations": [{"sensor_node_id": "C1", "signals": {"syn_backlog_growth_ratio": .8}}]}
        analyzer.analyze_step(model, {**initial, "vector": [10.]}, attack_state=signal, step_index=1, time_seconds=5)
        result = analyzer.analyze_step(model, {**initial, "vector": [99.]},
                                       attack_state={**signal, **fields}, step_index=2, time_seconds=10)
        incident = result["incident_forecast"]
        assert incident["target_utilization_ids"] == (["C1"] if has_target else [])
        for point in incident["horizons"]:
            if has_target:
                assert point["metrics"][metric] == 75.
                assert point["unforced_metrics"][metric] < 75.
            else:
                assert metric not in point["metrics"] and metric not in point["unforced_metrics"]


@pytest.mark.parametrize("detail", ["full", "summary"])
def test_server_load_uses_its_own_observed_trend_and_healthy_reference(detail):
    from src.gnet9.runtime_metrics import compact_runtime_state, network_runtime_metrics

    model = GNetBaselineBuilder().build()
    metric = "OBS.maximum_target_utilization_percent"
    state = {"metric_names": [metric], "vector": [0.]}
    runtime = network_runtime_metrics(model, [], detail="full")
    next(n for n in runtime["nodes"] if n["id"] == "SRV_DATA")["metrics"]["cpu_load_percent"] = 20.
    if detail == "summary":
        runtime = compact_runtime_state(runtime)
    analyzer = KoopmanOnlineAnalyzer.from_t0(model, state, step_seconds=2, runtime_state=runtime)
    signals = [{"sensor_node_id": "SRV_DATA", "signals": {"dns_query_pressure_ratio": .5}}]

    def observe(step, current, *, active=True, future=400):
        readings = [{"target_id": node, "estimated_resource_utilization_percent": load}
                    for node, load in (("SRV_DATA", current), ("SRV_MEDIA", 99.))]
        return analyzer.analyze_step(model, {**state, "vector": [99.]}, step_index=step, time_seconds=2*step,
                                     attack_state={"target_observations": readings,
                                                   "signature_observations": signals if active else [],
                                                   "future_attack_step": future})["incident_forecast"]

    observe(1, 60.)
    issued = observe(2, 90.)
    assert issued["server_load_inputs"]["SRV_DATA"] == {
        "reference_cpu_percent": 20., "previous_load_percent": 60., "current_load_percent": 90.}
    projected = [p["metrics"][metric] for p in issued["horizons"]]
    # 90 + 0,85 × 30 превышает 100%. Следующий шаг от насыщения к 20% даёт 88%.
    assert projected[:2] == pytest.approx([100., 88.])
    assert projected[-1] == pytest.approx(20. + 80. * .85**9)
    observe(3, 0., active=False)
    assert [p["metrics"][metric] for p in issued["horizons"]] == projected
    observe(4, 0.)
    flat = observe(5, 0.)
    assert flat["target_load_assumption"] == "last_measured_level"
    assert all(p["metrics"][metric] == 0. for p in flat["horizons"])
    analyzer = KoopmanOnlineAnalyzer.from_t0(model, state, step_seconds=2, runtime_state=runtime)
    observe(1, 60., future=3)
    assert observe(2, 90., future=3)["horizons"] == issued["horizons"]


def test_concurrent_loads_decay_per_node_before_taking_the_group_maximum():
    model = GNetBaselineBuilder().build()
    metric = "OBS.maximum_target_utilization_percent"
    state = {"metric_names": [metric], "vector": [0.]}
    analyzer = KoopmanOnlineAnalyzer.from_t0(model, state, step_seconds=2)
    sensor = {"signature_observations": [{"sensor_node_id": node, "signals": {"syn_backlog_growth_ratio": .8}}
                                        for node in ("C1", "C2")]}
    analyzer.analyze_step(model, state, attack_state=sensor, step_index=1, time_seconds=2)
    loads = [{"target_id": n, "estimated_resource_utilization_percent": value}
             for n, value in [("C1", 0.), ("C2", 70.), ("C1", 100.)]]
    result = analyzer.analyze_step(model, {**state, "vector": [100.]},
                                   attack_state={**sensor, "target_observations": loads}, step_index=2, time_seconds=4)
    incident = result["incident_forecast"]
    assert incident["target_load_ranges_percent"] == {"C1": [0., 100.], "C2": [70., 70.]}
    assert incident["target_load_assumption"] == "decaying_excess_above_concurrent_minimum"
    assert incident["horizons"][0]["metrics"][metric] == pytest.approx(85.)
    assert incident["horizons"][-1]["metrics"][metric] == pytest.approx(70.)


def test_saturation_history_distinguishes_a_missing_end_and_a_measured_drop():
    from src.gnet9.incident_forecast import ServerPeakHistory

    history = ServerPeakHistory()
    previous = None
    for current in (70., 100., 100., None, 100., 40., 100., 100., 100., 90.):
        bounds = None if current is None else (current, current)
        history.observe(bounds, previous)
        previous = bounds
    # Возобновление измерений сразу на 100% не доказывает начало второго пика.
    assert history.lengths == [2, 3]
    assert history.censored_count == 1
    median = history.estimate(90., 100.)
    # Одна длина ≥2 и одна ровно 3: нижняя из двух лежит между 2 и 3.
    assert (median["median_samples"], median["median_upper_samples"]) == (2, 3)
    history.observe((100., 100.), previous)
    history.observe((100., 100.), None)  # Пропущен шаг, новый участок начался на пределе.
    assert history.lengths == [2, 3, 1] and history.censored_count == 2
    assert history.current_samples == 0
    history.observe((100., 100.), (60., 80.))
    history.observe((60., 80.), (100., 100.))
    assert history.completed_lengths == [3, 1]


def test_media_peak_uses_only_earlier_samples_of_the_same_server():
    from src.gnet9.runtime_metrics import network_runtime_metrics

    model = GNetBaselineBuilder().build()
    metric = "OBS.maximum_target_utilization_percent"
    state = {"metric_names": [metric], "vector": [0.]}
    runtime = network_runtime_metrics(model, [], detail="summary")
    analyzer = KoopmanOnlineAnalyzer.from_t0(model, state, step_seconds=2, runtime_state=runtime)

    def observe(step, load, targets=(), future=999):
        readings = [{"target_id": node, "estimated_resource_utilization_percent": value}
                    for node, value in (("SRV_MEDIA", load), ("SRV_DATA", load if targets else 14.))
                    if value is not None]
        signals = [{"sensor_node_id": node, "signals": {"application_work_pressure_ratio": .7}} for node in targets]
        return analyzer.analyze_step(model, state, step_index=step, time_seconds=2*step, attack_state={
            "target_observations": readings, "signature_observations": signals, "future_attack_step": future,
        })["incident_forecast"]

    for step, load in enumerate((62., 84., 100., 100., 100., None)):
        observe(step, load)
    targets = ("SRV_MEDIA", "SRV_DATA")
    observe(6, 62., targets)
    forecast = observe(7, 84., targets)
    cases = {c["target_ids"][0]: c for c in forecast["cases"]}
    media = cases["SRV_MEDIA"]
    history = media["server_load_inputs"]["SRV_MEDIA"]["peak_history"]
    assert history == {"past_peaks": 1, "censored_peaks": 1, "median_samples": 3, "median_upper_samples": None,
                       "already_observed_samples": 0, "forecast_peak_samples": 3}
    loads = [p["metrics"][metric] for p in media["horizons"]]
    assert loads[:4] == pytest.approx([100., 100., 100., 18. + .85 * 82.])
    assert cases["SRV_DATA"]["horizons"][1]["metrics"][metric] < 100.
    observe(8, 100.)
    observe(9, 100., ("SRV_MEDIA",))
    during = observe(10, 100., ("SRV_MEDIA",))
    assert during["server_load_inputs"]["SRV_MEDIA"]["peak_history"]["already_observed_samples"] == 3
    assert during["horizons"][0]["metrics"][metric] == pytest.approx(18. + .85 * 82.)
    assert [p["metrics"][metric] for p in media["horizons"]] == loads


def test_first_media_peak_requires_rising_work_at_the_same_server_and_ignores_future():
    from src.gnet9.runtime_metrics import network_runtime_metrics

    model = GNetBaselineBuilder().build()
    metric = "OBS.maximum_target_utilization_percent"
    state = {"metric_names": [metric], "vector": [0.]}
    runtime = network_runtime_metrics(model, [], detail="summary")

    def issue(current_pressure, future, *, rising_neighbor=False, next_load=100.):
        analyzer = KoopmanOnlineAnalyzer.from_t0(model, state, step_seconds=2, runtime_state=runtime)
        for step, load, pressure in ((1, 62., .5), (2, 84., current_pressure)):
            observations = [{"sensor_node_id": "SRV_MEDIA", "signals": {"application_work_pressure_ratio": pressure}}]
            if rising_neighbor:
                observations.append({"sensor_node_id": "SRV_DATA",
                                     "signals": {"application_work_pressure_ratio": .25 * step}})
            attacks = {"signature_observations": observations, "future_attack_step": future,
                       "target_observations": [{"target_id": "SRV_MEDIA", "estimated_resource_utilization_percent": load}]}
            result = analyzer.analyze_step(model, state, step_index=step, time_seconds=2*step, attack_state=attacks)
        case = next(c for c in result["incident_forecast"]["cases"] if c["target_ids"] == ["SRV_MEDIA"])
        published = deepcopy(case)
        analyzer.analyze_step(model, state, step_index=3, time_seconds=6, attack_state={
            "signature_observations": [],
            "target_observations": [{"target_id": "SRV_MEDIA", "estimated_resource_utilization_percent": next_load}]})
        assert case == published
        return case

    issued = issue(.75, 4)
    loads = [p["metrics"][metric] for p in issued["horizons"]]
    # При B=18, P=62, C=84 спрос на 9-й шаг равен 103,43%, на 10-й — 97,24%.
    assert loads[:9] == [100.] * 9
    assert loads[9] == pytest.approx(87.7)
    assert issued["server_load_inputs"]["SRV_MEDIA"]["workload_peak"]["forecast_peak_samples"] == 9
    assert issue(.75, 90, next_load=18.)["horizons"] == issued["horizons"]
    for pressure in (.5, .25):
        unchanged = issue(pressure, 4, rising_neighbor=True)
        assert unchanged["horizons"][1]["metrics"][metric] == pytest.approx(87.7)


def test_workload_peak_weights_completed_and_interrupted_history_within_horizon():
    from src.gnet9.incident_forecast import ServerPeakHistory, _workload_peak

    evidence = [{"target_id": "S", "signals": {"application_work_pressure_ratio": .75},
                 "previous_signals": {"application_work_pressure_ratio": .5}}]

    def samples(history, horizon=10):
        prediction = _workload_peak("S", evidence, 18., 62., 84., .85, horizon, history.estimate(84., 100.))
        return prediction["forecast_peak_samples"]

    # Одна завершённая серия в 3 отсчёта и текущая оценка 9 дают 6.
    assert samples(ServerPeakHistory(lengths=[3], completed_lengths=[3])) == 6
    assert samples(ServerPeakHistory(lengths=[3]*5, completed_lengths=[3]*5)) == 4
    # Только завершённая серия задаёт верхнюю границу. (9 + 4) / 2 → 7.
    assert samples(ServerPeakHistory(lengths=[2, 4], completed_lengths=[4])) == 7
    assert samples(ServerPeakHistory(lengths=[2])) == 9
    assert samples(ServerPeakHistory(lengths=[12]), horizon=5) == 5


def test_observation_then_single_forecast_then_reset_with_new_episode():
    model = GNetBaselineBuilder().build()
    metric = "OBS.legitimate_loss_ratio"
    state = {"metric_names": [metric], "vector": [0.]}
    analyzer = KoopmanOnlineAnalyzer.from_t0(model, state, step_seconds=3)
    evidence = {"sensor_node_id": "C1", "signals": {"distinct_probed_services_count": 8}}
    event = {"signature_observations": [evidence]}
    original = deepcopy(event)

    def observe(step, loss, observation):
        return analyzer.analyze_step(model, {**state, "vector": [loss]},
                                     attack_state=observation, step_index=step,
                                     time_seconds=step * 3)["incident_forecast"]

    for step in (0, 1):
        dormant = observe(step, 0., {"future_attack_step": 2, "target_id": "C1",
                                     "signature_observations": [{"sensor_node_id": "C1",
                                                                 "signals": {"interval_seconds": 3}}]})
        assert dormant["status"] == "monitoring" and not dormant["horizons"]
    pending = observe(2, .2, event)
    assert pending["status"] == "pending" and not pending["horizons"]
    issued = observe(3, .3, event)
    assert (issued["detected_step"], issued["issued_step"]) == (2, 3)
    assert issued["status"] == "issued" and issued["target_ids"] == ["C1"]
    assert [row["target_time_seconds"] for row in issued["horizons"]] == [12, 15, 18, 21, 24, 27, 30]
    # За 3 с K = 0,85^(3/2). Последний импульс u = 0,3 − 0,2K.
    first, second = issued["horizons"][:2]
    assert first["metrics"][metric] == pytest.approx(.378366128)
    assert second["metrics"][metric] == pytest.approx(.296510884)
    assert second["sustained_metrics"][metric] == pytest.approx(.439778628)
    assert first["unforced_metrics"][metric] == pytest.approx(.235098384)
    assert issued["lyapunov_stability_factor"] == pytest.approx(.614125)
    assert issued["spectrum"]["spectral_radius"] == pytest.approx(.783661279)
    assert observe(4, .4, event)["status"] == "active"
    assert observe(5, 0., {})["status"] == "monitoring"
    assert observe(6, .1, event)["status"] == "pending"
    # Короткий однокадровый сигнал также даёт прогноз на следующем шаге.
    recovered = observe(7, 0., {"events": [{"kind": "hidden", "target_id": "other"}]})
    assert (recovered["status"], recovered["detected_step"], recovered["target_ids"]) == ("issued", 6, ["C1"])
    assert recovered["horizons"][0]["metrics"][metric] == 0.
    assert event == original


def test_legacy_sensor_samples_and_empty_modern_channel():
    hidden = {"kind": "irrelevant", "attack_id": "secret", "start_step": 999}
    legacy = {"events": [{**hidden, "target_id": "router", "sensor_signals": {
        "authentication_failure_ratio": .9, "future_intensity": 4.}}]}
    assert measured_signatures(legacy) == [{"sensor_node_id": "router",
                                            "signals": {"authentication_failure_ratio": .9}}]
    assert measured_signatures({**legacy, "signature_observations": []}) == []


def test_local_geometry_can_detect_an_affected_link_without_signature():
    def block(distance, entity, innovation):
        return {"hausdorff_mahalanobis_to_t0": distance,
                "top_deformed_entities": [{"entity_id": entity, "innovation_chi_square": innovation}]}
    local = {"innovation_chi_square_threshold": 24.7,
             "vertices": block(0., "untouched", 0.), "edges": block(5., ("a", "b"), 25.)}
    assert geometric_alarm(local, degraded=True) == ["a", "b"]
    assert geometric_alarm(local, degraded=False) == []


def test_changed_positive_channels_on_one_sensor_trigger_separate_forecasts():
    model = GNetBaselineBuilder().build()
    state = {"metric_names": ["OBS.legitimate_loss_ratio"], "vector": [0.]}
    analyzer = KoopmanOnlineAnalyzer.from_t0(model, state, step_seconds=5)

    def step(i, auth, syn):
        signals = {"authentication_failure_ratio": auth, "syn_backlog_growth_ratio": syn}
        return analyzer.analyze_step(model, state, attack_state={"signature_observations": [
            {"sensor_node_id": "C1", "signals": signals}]}, step_index=i, time_seconds=5*i)["incident_forecast"]

    assert step(1, 1., 0.)["status"] == "pending"
    first = step(2, 0., .7)
    assert first["detected_step"] == 1 and first["pending_target_ids"] == ["C1"]
    assert first["forcing_assumption"] == "unforced_recovery"
    second = step(3, 0., .8)
    assert second["detected_step"] == 2 and not second["pending_target_ids"]
    assert second["forcing_assumption"] == "last_observed_disturbance_one_interval"


def test_runtime_resets_observation_window_only_after_consequence_rollout():
    model = GNetBaselineBuilder().build()
    run = simulate_stationary_dynamics(model, DynamicsConfig(
        attack_scenario="mitre-demo", attack_start_step=2, step_count=3, step_seconds=5,
        snapshot_detail="summary", packet_detail="summary",
    ))
    snapshots = run["snapshots"]
    assert [s["incident_forecast"]["status"] for s in snapshots] == ["monitoring", "monitoring", "pending", "issued"]
    for s in snapshots:
        reasons = s["koopman"]["kalman_filter"]["local_observation"]["window"]["global_reset_reasons"]
        assert reasons == (["post_incident_forecast"] if s["incident_forecast"]["horizons"] else [])
    assert snapshots[0]["koopman"]["ideal_operator_fingerprint"] == snapshots[-1]["koopman"]["ideal_operator_fingerprint"]
    assert not snapshots[-1]["koopman"]["nominal_training"]["transition_accepted"]


def test_nominal_training_changes_forecast_of_line_load_without_changing_damage_axes():
    model = GNetBaselineBuilder().build()
    load = "EDGE.utilization.mean"
    metrics = ["OBS.legitimate_loss_ratio", "OBS.legitimate_delivery_ratio",
               "OBS.gold_sla_compliance_ratio", "OBS.silver_delivery_ratio",
               "OBS.bronze_delivery_ratio", "OBS.maximum_target_utilization_percent", load]
    reference = {"metric_names": metrics, "vector": [0., 1., 1., 1., 1., 0., .1]}
    signal = {"signature_observations": [{"sensor_node_id": "C1", "signals": {"syn_backlog_growth_ratio": .8}}],
              "target_observations": [{"target_id": "C1", "estimated_resource_utilization_percent": 0.}]}

    def project(last_healthy_load):
        analyzer = KoopmanOnlineAnalyzer.from_t0(
            model, reference, step_seconds=5, kalman_process_variance=1., kalman_measurement_variance=.0001,
        )
        for i, observed_load in enumerate((.1, .9, last_healthy_load, .3, 1.2)):
            state = {**reference, "vector": [*reference["vector"][:-1], observed_load]}
            result = analyzer.analyze_step(model, state, attack_state=signal if i >= 3 else {},
                                           step_index=i, time_seconds=5*i)
        return result

    low, high = project(.1), project(.9)
    low_point, high_point = [result["incident_forecast"]["horizons"][0]["metrics"] for result in (low, high)]
    # x_next = x_now + K(x_now - x_previous); обе модели видят 0,3 и 1,2.
    for result, point in ((low, low_point), (high, high_point)):
        coefficient = result["nominal_training"]["diagonal_coefficients_used"][-1]
        assert point[load] == pytest.approx(1.2 + .9 * coefficient)
        assert result["incident_forecast"]["consequence_pressure"] == 0.
    assert high_point[load] > low_point[load] + .8
    assert [high_point[key] for key in metrics[:-1]] == [low_point[key] for key in metrics[:-1]]


def test_offered_load_above_service_capacity_cannot_train_the_healthy_operator():
    model = GNetBaselineBuilder().build()
    state = {"metric_names": ["EDGE.utilization.mean"], "vector": [.3]}
    analyzer = KoopmanOnlineAnalyzer.from_t0(model, state, step_seconds=5)
    for i, load in enumerate((.3, 1.2, .4)):
        result = analyzer.analyze_step(model, {**state, "vector": [load]}, attack_state={},
                                       step_index=i, time_seconds=5*i)
        assert not result["nominal_training"]["transition_accepted"]
        assert result["nominal_training"]["observation_eligible"] == (load <= 1.)


def test_missing_sample_does_not_form_a_training_transition_or_delayed_release():
    model = GNetBaselineBuilder().build()
    state = {"metric_names": ["EDGE.utilization.mean"], "vector": [.3]}
    analyzer = KoopmanOnlineAnalyzer.from_t0(model, state, step_seconds=5)
    def observe(i, sensor):
        return analyzer.analyze_step(model, state, attack_state=sensor, step_index=i, time_seconds=5*i)
    observe(0, {})
    assert not observe(2, {})["nominal_training"]["transition_accepted"]
    detected = observe(3, {"signature_observations": [{"sensor_node_id": "C1",
                                                        "signals": {"syn_backlog_growth_ratio": .8}}]})
    assert detected["incident_forecast"]["status"] == "pending"
    assert observe(5, {})["incident_forecast"]["status"] == "monitoring"
    before = analyzer.analysis_revision
    with pytest.raises(ValueError):
        observe(5, {})
    assert analyzer.analysis_revision == before


def test_wrong_timestamp_cannot_consume_pending_forecast():
    model = GNetBaselineBuilder().build()
    state = {"metric_names": ["OBS.legitimate_loss_ratio"], "vector": [0.]}
    sensor = {"signature_observations": [{"sensor_node_id": "C1", "signals": {"syn_backlog_growth_ratio": .8}}]}
    analyzer = KoopmanOnlineAnalyzer.from_t0(model, state, step_seconds=5)
    analyzer.analyze_step(model, state, attack_state=sensor, step_index=1, time_seconds=105)
    for t in (105, 107, float("nan")):
        with pytest.raises(ValueError, match="Время"):
            analyzer.analyze_step(model, state, attack_state=sensor, step_index=2, time_seconds=t)
    issued = analyzer.analyze_step(model, state, attack_state=sensor, step_index=2, time_seconds=110)
    assert issued["incident_forecast"]["issued_time_seconds"] == 110
    assert issued["incident_forecast"]["horizons"][-1]["target_time_seconds"] == 130
