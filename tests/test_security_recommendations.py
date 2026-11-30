"""Прогноз помогает человеку и не изменяет условия наблюдаемой сети."""

from copy import deepcopy
import inspect
import json

import pytest

from src.gnet9 import koopman
from src.gnet9.attacks import apply_attack_effects, build_current_attack_flows
from src.gnet9.dynamics import DynamicsConfig, simulate_stationary_dynamics
from src.gnet9.packet_simulator import simulate_packet_snapshot
from src.gnet9.topology_builder import GNetBaselineBuilder


@pytest.fixture(scope="module")
def observed_run():
    model = GNetBaselineBuilder().build()
    reference = deepcopy(model.to_serializable())
    config = DynamicsConfig(step_count=24, step_seconds=2, attack_scenario="predictive-demo",
                            attack_start_step=16, attack_seed=42,
                            snapshot_detail="summary", packet_detail="flows")
    result = simulate_stationary_dynamics(model, config)
    assert model.to_serializable() == reference
    return model, config, result


def test_attacks_and_recommendations_preserve_routes_servers_and_t0(observed_run):
    _, _, result = observed_run
    snapshots = result["snapshots"]
    initial = {flow["client_node"]: (flow["route"], flow["reverse_route"], flow["server_node"])
               for flow in snapshots[0]["traffic"]["flows"]}
    assert result["ideal_t0"]["ok"]
    assert any(snapshot["attacks"]["active"] for snapshot in snapshots)
    assert len({snapshot["koopman"]["ideal_operator_fingerprint"] for snapshot in snapshots}) == 1
    for snapshot in snapshots:
        assert "remap" not in snapshot["arbitrator"]
        assert "prevention" not in snapshot["arbitrator"]
        assert "preventive_defense" not in snapshot["attacks"]
        assert "routing" not in snapshot["attacks"]
        assert snapshot["attacks"]["blocked_attack_packet_count"] == 0
        assert snapshot["attacks"]["attack_packet_count"] == snapshot["attacks"]["raw_attack_packet_count"]
        assert snapshot["attacks"]["route_observation"]["distance_ms"] == 0
        for flow in snapshot["traffic"]["flows"]:
            assert not flow.get("isolated") and not flow.get("quarantined")
            assert not flow.get("rerouted") and not flow.get("failover_active")
            if not flow.get("is_attack_traffic"):
                assert (flow["route"], flow["reverse_route"], flow["server_node"]) == initial[flow["client_node"]]


def test_recommendation_arrives_with_consequences_and_keeps_observed_window(observed_run):
    _, _, result = observed_run
    warning = next(snapshot for snapshot in result["snapshots"]
                   if snapshot["incident_forecast"]["status"] == "issued")
    recommendation = warning["arbitrator"]["recommendation"]
    assert recommendation["requires_human_action"] is True
    assert recommendation["execution_mode"] == "human_only"
    assert recommendation["target_ids"] == warning["incident_forecast"]["target_ids"]
    assert recommendation["forecast_window_start_seconds"] > warning["time_seconds"]
    assert recommendation["forecast_window_end_seconds"] == warning["incident_forecast"]["horizons"][-1]["target_time_seconds"]
    assert recommendation["steps_ru"]
    assert any("человек" in step for step in recommendation["steps_ru"])
    assert recommendation["sla_priority_order"] == ["gold", "silver", "bronze"]
    assert "defense_plan" not in recommendation
    assert "sdn_intent" not in recommendation


@pytest.mark.parametrize(("grade", "observed", "forecast"), [("silver", 1., .7), ("bronze", .8, 1.)])
def test_operator_plan_uses_first_at_risk_class_in_report_and_soc(observed_run, tmp_path, grade, observed, forecast):
    from src.gnet9.constants import SLA_COMPLIANCE_METRICS
    from src.gnet9.detection_rules import export_detection_rules
    from src.gnet9.run_report import export_run_summary

    model, _, result = observed_run
    step = deepcopy(next(s for s in result["snapshots"] if s["incident_forecast"]["status"] == "issued"))
    incident = step["koopman"]["incident_forecast"]
    for point in incident["horizons"]:
        point["metrics"].update({metric: (forecast if key == grade else 1.)
                                 for key, metric in SLA_COMPLIANCE_METRICS.items()})
    step["attacks"]["sla_restoration"]["tiers"] = [
        {"sla_grade": key, "flow_count": 10, "sla_compliant_flow_count": int(10 * (observed if key == grade else 1.))}
        for key in SLA_COMPLIANCE_METRICS]
    koopman.apply_koopman_to_arbitrator(step, step["koopman"], model=model)
    rec = step["arbitrator"]["recommendation"]
    game = step["arbitrator"]["game_theory"]
    priority = game["sla_priority"]
    assert priority["first_at_risk"] == grade
    assert priority["by_grade"][grade]["observed_compliance"] == pytest.approx(observed)
    assert priority["by_grade"][grade]["forecast_minimum_compliance"] == pytest.approx(forecast)
    assert rec["primary_action_ru"] == rec["steps_ru"][0]
    assert grade.title() in rec["primary_action_ru"]
    assert ("ожидаемого" if forecast < observed else "наблюдаемого") in rec["primary_action_ru"]
    if priority["gold_path_target_ids"]:
        assert any("Gold" in line and all(node in line for node in priority["gold_path_target_ids"]) for line in rec["steps_ru"])
    specific_steps = step["koopman"]["arbitrator_recommendation"]["steps_ru"]
    assert all(line in rec["steps_ru"] for line in specific_steps)
    export_detection_rules(model, [step], tmp_path / "rules")
    export_run_summary({"snapshots": [step]}, tmp_path)
    case = json.loads((tmp_path / "rules" / "soc_playbook.json").read_text(encoding="utf8"))["incidents"][0]
    assert case["game_theory"]["sla_priority"] == priority
    assert case["recommended_action"] == game["recommended_action"]
    assert case["source_confirmation_required"] and not case["source_confirmed"]
    assert case["primary_action_ru"] == rec["primary_action_ru"] == case["steps_ru"][0]
    assert rec["primary_action_ru"] in (tmp_path / "run_summary.md").read_text(encoding="utf8")


def test_empty_sla_classes_do_not_request_measurements_for_absent_traffic(observed_run):
    model, _, result = observed_run
    step = deepcopy(next(s for s in result["snapshots"] if s["incident_forecast"]["status"] == "issued"))
    step["attacks"]["sla_restoration"]["tiers"] = [
        {"sla_grade": name, "flow_count": 0, "sla_compliant_flow_count": 0} for name in ("gold", "silver", "bronze")]
    koopman.apply_koopman_to_arbitrator(step, step["koopman"], model=model)
    rec = step["arbitrator"]["recommendation"]
    assert step["arbitrator"]["game_theory"]["sla_priority"]["first_at_risk"] is None
    assert "нет учтённых потоков" in rec["primary_action_ru"]
    assert "Уточните телеметрию" not in rec["primary_action_ru"]


def test_recommendation_keeps_unknown_counts_in_original_sla_observation():
    advice = koopman._recommendation(0., "none", attack_state={"sla_restoration": {"tiers": [
        {"sla_grade": "gold", "flow_count": 10, "sla_compliant_flow_count": None},
        {"sla_grade": "silver", "flow_count": 0, "sla_compliant_flow_count": 0},
    ]}}, incident_confirmed=False, lyapunov_remap_pressure=0.)
    gold, silver, bronze = advice["sla_observation"]["tiers"]
    assert gold["flow_count"] == 10 and gold["sla_compliant_flow_count"] is None
    assert silver["flow_count"] == silver["sla_compliant_flow_count"] == 0
    assert bronze["flow_count"] is None and bronze["sla_compliant_flow_count"] is None


@pytest.mark.parametrize("gold_count", [None, 10, 0])
def test_unknown_higher_sla_prompts_for_measurement_only_when_traffic_may_exist(observed_run, gold_count):
    from src.gnet9.constants import SLA_COMPLIANCE_METRICS

    model, _, result = observed_run
    step = deepcopy(next(s for s in result["snapshots"] if s["incident_forecast"]["status"] == "issued"))
    incident = step["koopman"]["incident_forecast"]
    gold_node = next(n for n, row in model.graph.nodes(data=True)
                     if row.get("sla_grade") == "gold" and row.get("level") == "L1")
    incident["target_ids"] = [gold_node]
    for point in incident["horizons"]:
        point["metrics"].pop(SLA_COMPLIANCE_METRICS["gold"], None)
        point["metrics"][SLA_COMPLIANCE_METRICS["silver"]] = .6
    tiers = [{"sla_grade": "silver", "flow_count": 10, "sla_compliant_flow_count": 10}]
    if gold_count is not None:
        tiers.append({"sla_grade": "gold", "flow_count": gold_count})
    step["attacks"]["sla_restoration"]["tiers"] = tiers
    koopman.apply_koopman_to_arbitrator(step, step["koopman"], model=model)
    rec = step["arbitrator"]["recommendation"]
    assert rec["sla_priority"]["first_at_risk"] == "silver"
    assert ("Уточните телеметрию SLA для Gold" in rec["primary_action_ru"]) == (gold_count != 0)
    assert "Silver" in rec["primary_action_ru"]
    assert gold_node in rec["gold_path_review_ru"]
    assert all("сначала золотой" not in line for line in rec["steps_ru"])


def test_recommendation_text_cannot_change_future_observations(observed_run, monkeypatch):
    model, config, reference = observed_run
    original = koopman._recommendation

    def altered(*args, **kwargs):
        return original(*args, **kwargs) | {"steps_ru": ["Проверка независимости текста"]}

    monkeypatch.setattr(koopman, "_recommendation", altered)
    actual = simulate_stationary_dynamics(model, config)
    for before, after in zip(reference["snapshots"], actual["snapshots"]):
        assert before["traffic"] == after["traffic"]
        assert before["attacks"] == after["attacks"]
        assert before["state_vector"] == after["state_vector"]
        assert before["koopman"]["forecast_risk_score"] == after["koopman"]["forecast_risk_score"]


def test_packet_model_has_no_control_plan_input():
    for function in (simulate_packet_snapshot, apply_attack_effects, build_current_attack_flows):
        assert "defense_plan" not in inspect.signature(function).parameters


def test_primary_action_identifies_the_power_check_from_the_operator_plan():
    from src.gnet9.koopman import _recommendation

    advice = _recommendation(0.8, "power_attack", attack_state={}, incident_confirmed=True,
                             lyapunov_remap_pressure=0.)
    assert "напряжение" in advice.get("primary_action_ru", "")
    assert advice["primary_action_ru"] in advice["steps_ru"]


def test_healthy_step_recommends_routine_monitoring_without_a_target():
    advice = koopman._recommendation(0., "none", attack_state={},
                                     incident_confirmed=False, lyapunov_remap_pressure=0.)
    assert advice["requires_human_action"] is False
    assert "штатное наблюдение" in advice["primary_action_ru"]
    assert advice["primary_action_ru"] in advice["steps_ru"]
