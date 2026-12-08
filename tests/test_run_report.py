"""Краткий результат не подменяет отсутствие данных успехом."""

from copy import deepcopy
import csv
import json

import pytest

from main import _dynamics_export_view, export_step_log, export_stationary_dynamics
from src.gnet9.decision_dialogue import build_algorithm_dialogue
from src.gnet9.dynamics import _resilience_evaluation
from src.gnet9.incident_analysis import observed_target_loads
from src.gnet9.run_report import build_run_summary, evaluate_consequences, export_run_summary


def _snapshot(step, accepted, compliant=9, total=10):
    return {"step_index": step, "time_seconds": step * 2,
            "training": {"phase": "nominal_training", "nominal_transitions": int(accepted), "operator_updated": accepted},
            "koopman": {"nominal_training": {"transition_accepted": accepted}},
            "attacks": {"sla_restoration": {"tiers": [
                {"sla_grade": "gold", "flow_count": total, "sla_compliant_flow_count": compliant}]}}}


def _attack_step(step, gold, silver, bronze):
    tiers = [{"sla_grade": grade, "flow_count": 100, "sla_compliant_flow_count": value}
             for grade, value in zip(("gold", "silver", "bronze"), (gold, silver, bronze))
             if value is not None]
    return {"step_index": step, "time_seconds": step * 2,
            "attacks": {"active": True, "sla_restoration": {"tiers": tiers}}}


def test_consequences_score_only_matching_future_times_and_compare_persistence(tmp_path):
    loss = "OBS.legitimate_loss_ratio"
    def snapshot(step, seconds, measured):
        return {"step_index": step, "time_seconds": seconds,
                "state_vector": {"metric_names": [loss], "vector": [measured]}}

    issued = snapshot(2, 4, .1)
    issued["incident_forecast"] = {
        "status": "issued", "detected_step": 1, "detected_time_seconds": 2,
        "issued_step": 2, "issued_time_seconds": 4, "target_ids": ["R1"],
        "horizons": [
            {"horizon_seconds": h, "target_step": i, "target_time_seconds": 4+h,
             "metrics": {loss: .35}} for i, h in [(3, 2), (4, 4), (6, 8)]
        ]}
    result = export_run_summary({"snapshots": [snapshot(1, 2, .8), issued,
        snapshot(3, 6, .4), snapshot(4, 9, .35)]}, tmp_path)
    score = result["consequence_forecast"]
    assert score["issued_count"] == score["scored_points"] == 1
    assert score["missing_points"] == score["right_censored_points"] == 1
    metric = score["by_horizon_seconds"]["2"]["metrics"][loss]
    assert metric["count"] == 1
    assert metric["mae"] == pytest.approx(.05)
    assert metric["persistence_mae"] == pytest.approx(.3)
    report = (tmp_path / "run_summary.md").read_text(encoding="utf-8")
    assert "R1" in report and "0.05" in report and "0.3" in report
    assert "упреждение" not in report and "предупреждений по этому прогону" not in report


def test_replayed_forecast_cannot_score_its_own_or_an_earlier_observation():
    loss = "OBS.legitimate_loss_ratio"
    snapshots = [{"step_index": t, "time_seconds": t,
                  "state_vector": {"metric_names": [loss], "vector": [.1]}} for t in (1, 2, 3)]
    snapshots[1]["incident_forecast"] = {
        "status": "issued", "issued_step": 2, "issued_time_seconds": 2, "horizons": [
            {"horizon_seconds": 1, "target_step": t, "target_time_seconds": t,
             "metrics": {loss: .1}} for t in (1, 2, 3)]}
    metrics = build_run_summary({"snapshots": snapshots})["consequence_forecast"]
    assert metrics["scored_points"] == 1 and metrics["missing_points"] == 2


@pytest.mark.parametrize("issue", [{"issued_step": 3}, {"issued_time_seconds": 4}])
def test_replayed_forecast_must_match_its_issue_snapshot(issue):
    loss = "OBS.legitimate_loss_ratio"
    snapshots = [{"step_index": i, "time_seconds": i,
                  "state_vector": {"metric_names": [loss], "vector": [.1]}} for i in (2, 3)]
    snapshots[0]["incident_forecast"] = {
        "status": "issued", "issued_step": 2, "issued_time_seconds": 2, **issue,
        "horizons": [{"horizon_seconds": 1, "target_step": 3, "target_time_seconds": 3,
                      "metrics": {loss: .1}}]}
    score = evaluate_consequences(snapshots)
    assert score["missing_points"] == 1
    assert score["scored_points"] == score["right_censored_points"] == 0


def test_timestamp_beyond_record_is_a_mismatch_when_target_step_is_already_in_record():
    loss = "OBS.legitimate_loss_ratio"
    snapshots = [{"step_index": i, "time_seconds": i, "state_vector": {"metric_names": [loss], "vector": [.1]}}
                 for i in (1, 2)]
    snapshots[0]["incident_forecast"] = {"status": "issued", "issued_step": 1, "issued_time_seconds": 1,
        "horizons": [{"horizon_seconds": 3, "target_step": 2, "target_time_seconds": 4, "metrics": {loss: .1}}]}
    score = evaluate_consequences(snapshots)
    assert score["missing_points"] == 1 and score["right_censored_points"] == 0


def test_partial_coverage_uses_observed_populations_and_paired_errors():
    loss, delivery = "OBS.legitimate_loss_ratio", "OBS.legitimate_delivery_ratio"
    gold, silver = "OBS.gold_sla_compliance_ratio", "OBS.silver_delivery_ratio"
    target, load = "OBS.maximum_target_utilization_percent", "EDGE.utilization.mean"
    names = [loss, delivery, gold, silver, target, load]
    rows = [
        (1, [.2, .8, .7, 1., 95., .5], 100, 10, 0, [("A", 40), ("B", 95)]),
        (2, [0., 0., 1., .9, 0., 1.2], 0, 0, 10, []),
        (3, [.25, .75, .9, 1., 95., .8], 100, 10, 10, [("A", 65), ("B", 95)]),
    ]
    snapshots = [{"step_index": i, "time_seconds": i, "state_vector": {"metric_names": names, "vector": values},
                  "attacks": {"legitimate_packet_count": packets, "target_observations": [
                                  {"target_id": node, "estimated_resource_utilization_percent": load_pct}
                                  for node, load_pct in targets],
                              "sla_restoration": {"tiers": [{"sla_grade": "gold", "flow_count": g,
                                                             "sla_compliant_flow_count": round(values[2] * g)},
                                                            {"sla_grade": "silver", "flow_count": s,
                                                             "sla_compliant_flow_count": round(values[3] * s)}]}}}
                 for i, values, packets, g, s, targets in rows]
    forecasts = dict(zip(names, [.15, .85, .8, .95, 55., .9]))
    snapshots[0]["incident_forecast"] = {"status": "issued", "issued_step": 1, "issued_time_seconds": 1,
        "target_utilization_ids": ["A"],
        "horizons": [{"horizon_seconds": h, "target_step": 1 + h, "target_time_seconds": 1 + h,
                      "metrics": forecasts} for h in (1, 2, 3)]}
    score = evaluate_consequences(snapshots)
    first, second, censored = score["records"][0]["horizons"]
    assert score["records"][0]["target_utilization_ids"] == ["A"]
    assert score["records"][0]["issue_observed_metrics"][target] == 40.
    assert silver not in score["records"][0]["issue_observed_metrics"]
    assert first["observed_metrics"] == {silver: .9, load: 1.2}
    assert first["evaluation_status"] == second["evaluation_status"] == "scored"
    assert score["partially_scored_points"] == score["scored_points"] == 2
    assert score["right_censored_points"] == 1 and score["missing_points"] == 0
    assert censored["observed_metrics"] == {}
    by_horizon = score["by_horizon_seconds"]
    assert by_horizon["1"]["metrics"][silver]["count"] == 0
    assert by_horizon["1"]["metrics"][silver]["missing_count"] == 1
    assert by_horizon["1"]["metrics"][load]["mae"] == pytest.approx(.3)
    assert by_horizon["2"]["metrics"][target]["mae"] == 10.
    assert by_horizon["2"]["metrics"][target]["persistence_mae"] == 25.
    assert by_horizon["3"]["metrics"][target]["right_censored_count"] == 1


def test_target_load_requires_all_issue_targets_even_when_another_node_is_visible():
    metric = "OBS.maximum_target_utilization_percent"
    snapshots = [{"step_index": i, "time_seconds": i, "state_vector": {"metric_names": [metric], "vector": [80.]},
                  "attacks": {"target_observations": [
                      {"target_id": node, "estimated_resource_utilization_percent": 80.}
                      for node in nodes]}} for i, nodes in [(0, ["A", "B"]), (1, ["B", "C"])]]
    snapshots[0]["incident_forecast"] = {"status": "issued", "issued_step": 0, "issued_time_seconds": 0,
        "target_load_assumption": "fixed_targets",
        "horizons": [{"horizon_seconds": 1, "target_step": 1, "target_time_seconds": 1, "metrics": {metric: 80.}}]}
    score = evaluate_consequences(snapshots)
    assert score["records"][0]["target_utilization_ids"] == ["A", "B"]
    assert score["records"][0]["target_load_assumption"] == "fixed_targets"
    assert score["scored_points"] == 0 and score["missing_points"] == 1
    assert score["by_horizon_seconds"]["1"]["metrics"][metric]["mae"] is None


def test_target_loads_preserve_absence_and_validate_percentages():
    assert observed_target_loads({}) is None
    assert observed_target_loads({"target_observations": []}) == {}
    valid = {"target_id": "A", "estimated_resource_utilization_percent": 0.}
    for invalid in (None, True, float("nan"), float("inf"), -.1, 100.1):
        readings = [valid, {**valid, "target_id": "B"},
                    {"target_id": "B", "estimated_resource_utilization_percent": invalid}]
        for order in (readings, readings[::-1]):
            assert observed_target_loads({"target_observations": order}) == {"A": 0.}
    for unidentified in (None, {}, {"target_id": "  ", "estimated_resource_utilization_percent": 84.}):
        assert observed_target_loads({"target_observations": [valid, unidentified]}) == {}
    assert observed_target_loads({"target_observations": [valid, {**valid, "estimated_resource_utilization_percent": 100.},
                                                           {**valid, "target_id": "B"}]}) == {"A": 100., "B": 0.}


@pytest.mark.parametrize("first_load, loads, bounds, errors", [
    (100, [[100], [100], [100], [75]], [3, 3], [1, 1]),
    (100, [[100], [100], [100], []], [3, 4], [1, 2]),
    (100, [[100], [80, 100], [100], [75]], [1, 3], [1, 1]),
    (100, [[100], [60, 80], [], []], [1, 1], [1, 1]),
    (100, [[100], [100], [100], [100]], [4, 4], [2, 2]),
    (100, [[75], [], [], []], [0, 0], [2, 2]),
    (100, [[], [], [], []], None, None),
    (98, [[100], [100], [75], []], [2, 2], [2, 2]),
    (98, [[80, 100], [100], [75], []], None, None),
    (98, [[75], [100], [100], []], None, None),
])
def test_server_peak_scored_only_within_the_issued_horizon(tmp_path, first_load, loads, bounds, errors):
    metric = "OBS.maximum_target_utilization_percent"
    snapshots = [{"step_index": i, "time_seconds": 2*i, "attacks": {"target_observations": [
        {"target_id": "A", "estimated_resource_utilization_percent": v} for v in values]}}
        for i, values in enumerate([[80], *loads])]
    snapshots[0]["incident_forecast"] = {
        "status": "issued", "issued_step": 0, "issued_time_seconds": 0, "target_ids": ["A"],
        "target_utilization_ids": ["A"], "server_load_inputs": {"A": {"current_load_percent": 80.}},
        "horizons": [{"horizon_seconds": 2*i, "target_step": i, "target_time_seconds": 2*i, "metrics": {metric: v}}
                     for i, v in enumerate([first_load, 100, 90, 85], start=1)]}
    report = export_run_summary({"snapshots": snapshots}, tmp_path)
    record, = report["consequence_forecast"]["records"]
    markdown = (tmp_path / "run_summary.md").read_text(encoding="utf-8")
    if bounds is None:
        assert "peak_duration_check" not in record
    else:
        assert record["peak_duration_check"] == {"horizon_samples": 4, "forecast_samples": 2 if first_load == 100 else 0,
                                                 "observed_samples_range": bounds, "absolute_error_range": errors}
        assert "Длительность пика" in markdown


@pytest.mark.parametrize("missing_step", [0, 1])
def test_unavailable_target_metric_cannot_score_a_stale_node_reading(missing_step):
    metric = "OBS.maximum_target_utilization_percent"
    snapshots = [{"step_index": i, "time_seconds": i, "state_vector": {
        "unavailable_metric_names": [metric] if i == missing_step else []},
        "attacks": {"target_observations": [{"target_id": "A", "estimated_resource_utilization_percent": 90.}]}}
        for i in (0, 1)]
    snapshots[0]["incident_forecast"] = {"status": "issued", "issued_step": 0, "issued_time_seconds": 0,
        "target_utilization_ids": ["A"], "horizons": [
            {"horizon_seconds": 1, "target_step": 1, "target_time_seconds": 1, "metrics": {metric: 100.}}]}
    results = evaluate_consequences(snapshots)
    assert results["by_horizon_seconds"]["1"]["metrics"][metric]["count"] == 0
    assert metric not in results["records"][0]["horizons"][0]["observed_metrics"]


def test_unrelated_invalid_sensor_does_not_remove_a_scoped_target_from_forecast_scoring():
    metric = "OBS.maximum_target_utilization_percent"
    snapshots = [{"step_index": t, "time_seconds": t,
                  "state_vector": {"metric_names": [metric], "vector": [90.]},
                  "attacks": {"target_observations": [
                      {"target_id": "A", "estimated_resource_utilization_percent": value},
                      {"target_id": "B", "estimated_resource_utilization_percent": None}]}}
                 for t, value in ((1, 75.), (2, 65.))]
    snapshots[0]["incident_forecast"] = {
        "status": "issued", "issued_step": 1, "issued_time_seconds": 1, "target_utilization_ids": ["A"],
        "horizons": [{"horizon_seconds": 1, "target_step": 2, "target_time_seconds": 2, "metrics": {metric: 70.}}],
    }
    result = evaluate_consequences(snapshots)
    assert result["scored_points"] == 1
    record, = result["records"]
    assert record["issue_observed_metrics"][metric] == 75.
    assert record["horizons"][0]["observed_metrics"][metric] == 65.
    assert result["by_horizon_seconds"]["1"]["metrics"][metric]["mae"] == 5.


@pytest.mark.parametrize("scope", [[], ["A", "absent"]])
def test_empty_or_unmeasured_explicit_scope_does_not_use_another_target(scope):
    metric = "OBS.maximum_target_utilization_percent"
    snapshots = [{"step_index": i, "time_seconds": i,
                  "attacks": {"target_observations": [{"target_id": "A", "estimated_resource_utilization_percent": 20.}]},
                  "state_vector": {"metric_names": [metric], "vector": [20.]}} for i in (0, 1)]
    snapshots[0]["incident_forecast"] = {"status": "issued", "issued_step": 0, "issued_time_seconds": 0,
        "target_utilization_ids": scope,
        "horizons": [{"horizon_seconds": 1, "target_step": 1, "target_time_seconds": 1, "metrics": {metric: 20.}}]}
    score = evaluate_consequences(snapshots)
    assert score["scored_points"] == 0 and score["missing_points"] == 1
    record = score["records"][0]
    assert metric not in record["issue_observed_metrics"] and metric not in record["horizons"][0]["observed_metrics"]


def test_link_load_above_capacity_is_scored_in_capacity_units(tmp_path):
    load = "EDGE.utilization.mean"
    snapshots = [{"step_index": i, "time_seconds": 5 * i,
                  "state_vector": {"metric_names": [load], "vector": [value]}}
                 for i, value in [(1, .5), (2, 1.25)]]
    snapshots[0]["incident_forecast"] = {
        "status": "issued", "issued_step": 1, "issued_time_seconds": 5, "horizons": [
            {"horizon_seconds": 5, "target_step": 2, "target_time_seconds": 10, "metrics": {load: 1.1}}]}
    report = export_run_summary({"snapshots": snapshots}, tmp_path)
    quality = report["consequence_forecast"]["by_horizon_seconds"]["5"]["metrics"][load]
    assert quality["mae"] == pytest.approx(.15)
    assert quality["persistence_mae"] == .75
    assert quality["unit"] == "доля пропускной способности"
    assert "Средняя предложенная нагрузка линий" in (tmp_path / "run_summary.md").read_text(encoding="utf8")


def test_gold_priority_compares_concurrent_classes_and_records_first_exception():
    steps = [_attack_step(1, 90, 100, 85), _attack_step(2, 100, 80, 80)]
    result = _resilience_evaluation(steps, step_seconds=2)
    assert result["gold_never_worse_than_silver_or_bronze"] is False
    assert result["first_gold_disadvantage"] == {
        "step_index": 1, "time_seconds": 2, "compliance_ratio_by_grade": {
            "gold": .9, "silver": 1., "bronze": .85}}


@pytest.mark.parametrize(("levels", "expected"), [
    ([], None), ([(100, 100, 100)], True), ([(90, None, 80)], None),
    ([(90, None, 100)], False), ([(100, 100, 100), (90, None, 80)], None),
])
def test_gold_priority_requires_evidence(levels, expected):
    steps = [_attack_step(i, *values) for i, values in enumerate(levels, 1)]
    assert _resilience_evaluation(steps, step_seconds=2)["gold_never_worse_than_silver_or_bronze"] is expected


def test_brief_report_highlights_urgent_step_and_detailed_report_preserves_history(tmp_path):
    steps = [_snapshot(i, False) for i in (1, 2, 3)]
    for step, stage in zip(steps, ("prepare", "emergency", "emergency")):
        step["arbitrator"] = {"recommendation": {"response_stage": stage, "requires_human_action": True,
            "target_ids": ["A6"], "steps_ru": ["Проверьте питание узла."],
            "forecast_window_start_seconds": 8, "forecast_window_end_seconds": 10}}
    report = export_run_summary({"snapshots": steps}, tmp_path)
    text = (tmp_path / "run_summary.md").read_text(encoding="utf8")
    assert text.count("Проверьте питание узла.") == 1
    assert "Шаг 2" in text and "срочная защита" in text
    assert [item["step_index"] for item in report["recommendations"]] == [2]
    detailed = build_run_summary({"snapshots": steps}, detailed_output=True)
    assert len(detailed["recommendations"]) == 3


def test_accepted_training_and_sla_use_observed_transitions_and_flows(tmp_path):
    dynamics = {"config": {"attack_scenario": "none"},
        "training_summary": {"nominal_transitions": 1},
        "snapshots": [_snapshot(0, False, 10), _snapshot(1, True), _snapshot(2, False, 8)]}
    original = deepcopy(dynamics)
    report = export_run_summary(dynamics, tmp_path)
    assert report["training"]["accepted_transitions_before_first_detection"] == 1
    assert report["consequence_forecast"]["issued_count"] == 0
    assert report["consequence_forecast"]["by_horizon_seconds"] == {}
    row = report["sla"]["by_class"]["gold"]
    assert row["minimum_compliance_ratio"] == .8 and row["worst_step"] == 2
    assert row["accounted_flows_at_worst_step"] == 10
    assert report["sla"]["by_class"]["silver"]["minimum_compliance_ratio"] is None
    text = (tmp_path / "run_summary.md").read_text(encoding="utf-8")
    assert "80.00%" in text and "нет данных" in text
    assert json.loads((tmp_path / "run_summary.json").read_text(encoding="utf-8")) == report
    assert dynamics == original


def test_empty_sla_class_and_missing_observations_are_unavailable():
    report = build_run_summary({"snapshots": [_snapshot(1, False, 0, 0)]})
    assert report["sla"]["by_class"]["gold"]["minimum_compliance_ratio"] is None
    assert report["recommendations"] == []
    assert report["consequence_forecast"]["records"] == []
    assert report["sla"]["weighted_time_mean_ratio"] is None
    assert build_run_summary({})["training"]["accepted_transitions_before_first_detection"] is None


def test_parallel_cases_have_independent_plans_and_share_only_network_measurements(tmp_path):
    from src.gnet9.detection_rules import export_detection_rules

    load = "OBS.maximum_target_utilization_percent"
    loss = "OBS.legitimate_loss_ratio"
    issued, later = (_snapshot(step, False) for step in (2, 12))
    for snapshot, loads in ((issued, (90., 40.)), (later, (80., 30.))):
        snapshot["state_vector"] = {"metric_names": [loss], "vector": [.1]}
        snapshot["attacks"]["target_observations"] = [
            {"target_id": target, "estimated_resource_utilization_percent": level}
            for target, level in zip(("A", "B"), loads)]
    cases = []
    for target, technique, predicted in (("A", "T1204", 82.), ("B", None, 25.)):
        cases.append({
            "incident_id": f"case-{target}", "target_ids": [target], "target_utilization_ids": [target],
            "detected_step": 1, "detected_time_seconds": 2, "issued_step": 2, "issued_time_seconds": 4,
            "ambiguous_observation": technique is None,
            "metric_scope": {"network": [loss], "target": [load]},
            "horizons": [{"horizon_seconds": 20, "target_step": 12, "target_time_seconds": 24,
                          "metrics": {load: predicted, loss: .15}}],
            "recommendation": {"action": f"inspect-{target}", "steps_ru": [f"Проверить датчик {target}."]},
            "interpretation": {"classifications": [{"target_id": target, "technique_id": technique}],
                               "kill_chain": [{"stage": "execution", "label_ru": "Исполнение", "target_id": target,
                                               "technique_id": technique,
                                               "status": "hypothesis" if technique else "unknown"}]},
        })
    issued["incident_forecast"] = {"status": "issued", "cases": cases, "pending_cases": []}
    issued["arbitrator"] = {"recommendation": {"steps_ru": ["Общая рекомендация."]},
                            "trigger_card": {"signals": {"hausdorff": {"value": 0.}}, "attack_kind": "none",
                                             "response_stage": "observe", "reason_ru": "наблюдать"}}
    issued["koopman"]["lyapunov_derivative_per_second"] = 0.
    pending = [{"incident_id": "case-C", "status": "pending", "target_ids": ["C"],
                "detected_step": 12, "detected_time_seconds": 24}]
    later["incident_forecast"] = {"status": "pending", "cases": [], "pending_cases": pending, "pending_target_ids": ["C"]}
    dynamics = {"snapshots": [issued, later]}
    report = export_run_summary(dynamics, tmp_path)["consequence_forecast"]
    export_detection_rules(None, iter(dynamics["snapshots"]), tmp_path)
    playbook = json.loads((tmp_path / "soc_playbook.json").read_text(encoding="utf-8"))
    assert playbook["pending_cases_at_end"] == report["pending_cases_at_end"] == pending
    records = report["records"]
    assert [r["incident_id"] for r in records] == ["case-A", "case-B"]
    assert [r["horizons"][0]["observed_metrics"][load] for r in records] == [80., 30.]
    metrics = report["by_horizon_seconds"]["20"]["metrics"]
    assert metrics[loss]["count"] == 1 and metrics[loss]["mae"] == pytest.approx(.05)
    assert metrics[load]["count"] == 2 and metrics[load]["mae"] == pytest.approx(3.5)
    assert [r["recommended_action"] for r in playbook["incidents"]] == ["inspect-A", "inspect-B"]
    for plan, case in zip(playbook["incidents"], cases):
        assert plan["incident_id"] == case["incident_id"]
        assert plan["kill_chain"] == case["interpretation"]["kill_chain"]
        assert plan["expected_consequences"] == case["horizons"]
        assert plan["ambiguous_observation"] == case["ambiguous_observation"]

    export_step_log({"snapshots": [issued]}, tmp_path / "step_log.csv")
    with (tmp_path / "step_log.csv").open(encoding="utf-8-sig", newline="") as stream:
        row, = csv.DictReader(stream)
    episodes = json.loads(row["выпуски_по_инцидентам"])
    assert [ep["primary_action_ru"] for ep in episodes] == ["Проверить датчик A.", "Проверить датчик B."]
    assert [ep["final_metrics"][load] for ep in episodes] == [82., 25.]
    markdown = (tmp_path / "run_summary.md").read_text(encoding="utf-8")
    assert all(ep["incident_id"] in markdown and ep["primary_action_ru"] in markdown for ep in episodes)


def test_export_metadata_keeps_existing_keys_and_input_immutable():
    dynamics = {"config": {"packet_detail": "flows"}, "snapshots": [
        {"traffic": {"flows": [{"payload_bytes": 1}], "summary": {"packet_count": 1}}}]}
    original = deepcopy(dynamics)
    exported = _dynamics_export_view(dynamics, "summary")
    assert exported["export_metadata"]["time_unit"] == "s"
    assert "flows" not in exported["snapshots"][0]["traffic"]
    assert exported["snapshots"][0]["traffic"]["summary"]["packet_count"] == 1
    assert dynamics == original


def test_csv_missing_packet_observations_are_blank_and_actions_are_executed(tmp_path):
    snapshot = _snapshot(1, False)
    snapshot["koopman"].update(lyapunov_derivative_per_second=0., forecast_risk_score=0.)
    snapshot["arbitrator"] = {"trigger_card": {"signals": {"hausdorff": {"value": 0.}},
        "attack_kind": "none", "response_stage": "observe", "reason_ru": "наблюдать"}}
    # Имя этапа берём из существующего публичного словаря представления.
    from src.gnet9.constants import RESPONSE_STAGE_DISPLAY_NAMES
    snapshot["arbitrator"]["trigger_card"]["response_stage"] = next(iter(RESPONSE_STAGE_DISPLAY_NAMES))
    snapshot["arbitrator"]["recommendation"] = {"steps_ru": ["Проверьте журнал"]}
    target = tmp_path / "step_log.csv"
    export_step_log({"snapshots": [snapshot]}, target)
    with target.open(encoding="utf-8-sig", newline="") as stream:
        row = next(csv.DictReader(stream))
    assert row["обычный_трафик_пакетов_с"] == row["атаки_пакетов_с"] == ""
    assert row["отклонение_до_фильтра"] == ""
    assert row["SLA_gold"] == "0.9" and row["SLA_silver"] == ""
    assert row["рекомендации_человеку"] == "Проверьте журнал"
    assert "исполненные_действия" not in row
    assert row["переход_принят_в_обучение"] == "нет"


def test_nonfinite_json_is_rejected_without_overwriting_previous_result(tmp_path, monkeypatch):
    import main
    target = tmp_path / "network_dynamics.json"
    target.write_text("previous result", encoding="utf-8")
    monkeypatch.setattr(main, "simulate_stationary_dynamics", lambda *args, **kwargs: {
        "config": {"packet_detail": "summary"}, "snapshots": [], "invalid_value": float("nan")})
    with pytest.raises(ValueError):
        export_stationary_dynamics(None, target)
    assert target.read_text(encoding="utf-8") == "previous result"
    assert not (tmp_path / "run_summary.json").exists()


def test_dialogue_distinguishes_proposed_plan_from_executed_actions():
    snapshot = _snapshot(1, False)
    snapshot["arbitrator"] = {"recommendation": {"action": "OBSERVE", "steps_ru": ["Проверьте журнал"]}}
    snapshot["koopman"]["kalman_filter"] = {"applied_to_nominal_observation": False}
    report = build_algorithm_dialogue({"snapshots": [snapshot]})
    turns = {turn["algorithm"]: turn for turn in report["records"][0]["turns"]}
    assert "Рекомендация человеку" in turns["Выбор защитного действия"]["message_ru"]
    assert "Вальда" not in turns["Выбор защитного действия"]["message_ru"]
    assert turns["Рекомендации человеку и качество услуг"]["evidence"]["recommendation"]["steps_ru"] == ["Проверьте журнал"]
    assert "Сглаживание обойдено" in turns["Нормировка и фильтр Калмана"]["message_ru"]


@pytest.mark.parametrize("mode, criterion", [
    ("pure_nash", "Нэша"),
    ("wald_maximin_fixed_load_scenarios", "Вальда"),
])
def test_report_dialogue_and_soc_export_the_same_game_choice(tmp_path, mode, criterion):
    from src.gnet9.detection_rules import export_detection_rules

    action = "VERIFY_INCIDENT"
    game = {"selection_mode": mode, "selection_reason_ru": "Пояснение арбитра.",
            "recommended_action": action, "selected": {"attacker_action": "nominal"}}
    snapshot = _snapshot(2, False)
    snapshot["incident_forecast"] = {"status": "issued", "issued_step": 2, "issued_time_seconds": 4,
        "detected_step": 1, "detected_time_seconds": 2, "target_ids": ["R1"], "horizons": [],
        "game_theory": game}
    snapshot["arbitrator"] = {"game_theory": game, "recommendation": {"action": action}}
    dynamics = {"snapshots": [snapshot]}

    report = export_run_summary(dynamics, tmp_path)
    dialogue = build_algorithm_dialogue(dynamics)["records"][0]["turns"]
    turn = next(item for item in dialogue if item["algorithm"] == "Выбор защитного действия")
    export_detection_rules(None, [snapshot], tmp_path)
    case = json.loads((tmp_path / "soc_playbook.json").read_text(encoding="utf-8"))["incidents"][0]

    assert case["recommended_action"] == action
    assert case["game_theory"] == report["consequence_forecast"]["records"][0]["game_theory"] == game
    expected = f"Рекомендация человеку по {'равновесию' if mode == 'pure_nash' else 'критерию'} {criterion}"
    for message in (turn["message_ru"], (tmp_path / "run_summary.md").read_text(encoding="utf-8")):
        assert expected in message and game["selection_reason_ru"] in message
    assert turn["evidence"]["selected_load"] == "nominal"
    assert turn["evidence"]["worst_case_load"] == ("nominal" if mode.startswith("wald") else None)
