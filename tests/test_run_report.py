"""Краткий результат не подменяет отсутствие данных успехом."""

from copy import deepcopy
import csv
import json

import pytest

from main import _dynamics_export_view, export_step_log, export_stationary_dynamics
from src.gnet9.decision_dialogue import build_algorithm_dialogue
from src.gnet9.dynamics import _resilience_evaluation
from src.gnet9.run_report import build_run_summary, export_run_summary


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
