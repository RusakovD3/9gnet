"""Проверки причинности, геометрии и восстановления телеметрии."""
import numpy as np
import pytest


def test_geometric_alarm_requires_same_observed_path_even_outside_top_five():
    from src.gnet9.incident_forecast import geometric_alarm
    local = {"vertices": {"joint_outlier_ids": ["other", "client"]},
             "edges": {"joint_outlier_ids": [["router", "server"], ["other", "router"]]}}
    flows = [{"client_node": "client", "slo_evaluation": {"compliant": False},
              "route": ["client", "router", "server"]},
             {"client_node": "other", "slo_evaluation": {"compliant": True}, "route": ["other", "router"]}]
    assert geometric_alarm(local, degraded=True, flows=flows) == ["client", "router", "server"]
    assert geometric_alarm(local, degraded=True, flows=flows[1:]) == []


def test_isolated_geometric_spike_does_not_open_an_attack_or_erase_sla_observation():
    from src.gnet9.incident_forecast import IncidentMonitor
    monitor = IncidentMonitor()
    def observe(step, targets):
        return monitor.observe(step=step, time=step*2, signatures=[], geometric_targets=targets,
                               local=None, runtime_state={}, model=None)[0]
    assert observe(1, ["A"])["status"] == "monitoring"
    assert observe(2, ["B"])["status"] == "monitoring"
    assert observe(4, ["B"])["status"] == "monitoring"
    assert observe(5, ["B"])["pending_target_ids"] == ["B"]
    assert observe(6, [])["issued_step"] == 6


def test_distance_to_union_of_resource_limits():
    from src.gnet9.target_objectives import failure_distance
    runtime = {"node_ids": ["A", "B"], "vertex_metric_names": ["cpu_load_percent", "mean_delay_ms"],
               "vertex_vectors": [[42.5, 8.], [76.5, 4.]]}
    point = failure_distance(runtime, {}, {"A", "B"})
    assert point["distance"] == pytest.approx(.1)
    assert (point["node_id"], point["metric_id"], point["unit"]) == ("B", "cpu_load_percent", "%")
    assert failure_distance(runtime, {}, {"A"})["distance"] == pytest.approx(.2)
    assert failure_distance(runtime, {"A": 85.}, {"A"})["compliant"] is True
    failed = failure_distance(runtime, {"A": 90.}, {"A"})
    assert failed["distance"] == 0 and failed["compliant"] is False
    assert failure_distance({}, {}, {"A"})["distance"] is None


def test_sparse_series_recovers_all_levels_current_values_and_availability(tmp_path):
    from src.gnet9.dynamics import DynamicsConfig, simulate_stationary_dynamics
    from src.gnet9.topology_builder import GNetBaselineBuilder
    from src.gnet9.tensor_series import TensorSeries, read_tensor_frame
    model = GNetBaselineBuilder().build()
    recorder = TensorSeries(model)
    config = DynamicsConfig(step_count=2, step_seconds=2, snapshot_detail="tensor",
                            packet_detail="summary", normal_traffic_seed=44)
    run = simulate_stationary_dynamics(model, config, tensor_recorder=recorder)
    path = tmp_path / "tensor.npz"
    result = recorder.save(path)
    assert result["reconstructed_fraction"] == 1
    assert result["shape"][1] == 9 and result["shape"][-1] == 3
    with np.load(path, allow_pickle=False) as archive:
        coordinates = archive["coordinates"]
        assert coordinates.shape[1] == 4 and len(set(map(tuple, coordinates))) == len(coordinates)
    for snap in run["snapshots"]:
        frame = read_tensor_frame(path, snap["time_seconds"])
        runtime = snap["traffic"]["network_state"]
        for level, items in snap["tensor_state"]["by_level"].items():
            for item in items:
                entity = item.get("node_id") or (item["source"], item["target"])
                assert frame[level, entity, item["tensor_name"]] == item["metrics"]
        for node, values in zip(runtime["node_ids"], runtime["vertex_vectors"]):
            observed = frame[model.graph.nodes[node]["level"], node, "vertex"]
            assert list(observed.values()) == values
        for edge, values in zip(runtime["edge_ids"], runtime["edge_vectors"]):
            assert list(frame["L3", tuple(edge), "link"].values()) == values
        assert not any(runtime["edge_jitter_available"])
        assert snap["failure_distance"]["distance"] is not None
    with pytest.raises(KeyError):
        read_tensor_frame(path, 3)


def test_map_reports_measured_sla_degradation_even_without_scenario_labels():
    from types import SimpleNamespace
    import networkx as nx
    from src.gnet9.flow_details import _interactive_snapshot_summary
    model = SimpleNamespace(graph=nx.Graph())
    tier = {"sla_grade": "gold", "flow_count": 10, "sla_compliant_flow_count": 9}
    snap = {"step_index": 1, "incident_forecast": {"status": "monitoring"},
            "attacks": {"active": False, "sla_restoration": {"tiers": [tier]}}}
    assert "НАБЛЮДАЕМОЕ ВОЗДЕЙСТВИЕ" in _interactive_snapshot_summary(snap, [], {}, True, model)
    tier["sla_compliant_flow_count"] = 10
    snap["attacks"]["active"] = True
    assert "ШТАТНОЕ НАБЛЮДЕНИЕ" in _interactive_snapshot_summary(snap, [], {}, True, model)


def test_playbook_preserves_issued_card_and_separates_later_sensor_readings(tmp_path):
    import json
    from src.gnet9.detection_rules import export_detection_rules

    case = {"incident_id": "OBS-1-1", "target_ids": ["A"], "issued_step": 2, "issued_time_seconds": 4,
            "detected_step": 1, "detected_time_seconds": 2, "horizons": [],
            "interpretation": {"classifications": [{"target_id": "A", "technique_id": None}]},
            "recommendation": {"primary_action_ru": "Сверить журнал.", "sla_observation": {"tiers": [
                {"sla_grade": "gold", "flow_count": 48, "sla_compliant_flow_count": 25}]}},
            "target_objectives": [{"target_id": "A", "criteria": [], "dependencies": [
                {"grade": "gold", "service": "voice", "flow_count": 14},
                {"grade": "bronze", "service": "voice", "flow_count": 146}]}]}
    update = {"incident_id": "OBS-1-1", "step_index": 3, "time_seconds": 6,
              "interpretation": {"classifications": [{"target_id": "A", "technique_id": "T1041"}]}}
    def save(*frames):
        export_detection_rules(None, ({"incident_forecast": f} for f in frames), tmp_path)
        return json.loads((tmp_path / "soc_playbook.json").read_bytes())

    issued = save({"cases": [case]})
    review = save({"cases": [case]}, {"classification_updates": [update]})
    assert issued["incidents"] == review["incidents"]
    assert review["classification_updates"][0]["techniques"] == ["T1041"]
    text = (tmp_path / "soc_playbook.md").read_text(encoding="utf-8")
    top = text.split("<details>")[0]
    assert "25 из 48" in top and "14 Gold из 160" in top and "Сверить журнал." in top
    assert "Уточнение на шаге 3 (6 с) — T1041" in top


def test_menu_and_explicit_map_do_not_silently_change_scenario(monkeypatch):
    from main import parse_args
    answers = iter(["bad", "1", "3", "2", "44", "1"])
    monkeypatch.setattr("builtins.input", lambda _: next(answers))
    args = parse_args(["--menu"])
    assert (args.steps, args.step_seconds, args.seed, args.attacks) == (3, 2, 44, "none")
    assert args.show_flows and args.new_run
    args = parse_args(["--map", "--tensor"])
    assert args.show_flows and args.attacks == "none" and args.tensor
    assert parse_args(["--show-flows"]).attacks == "overlap"
