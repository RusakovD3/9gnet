import pytest

from src.gnet9.arbitrator import evaluate_defense_game
from src.gnet9.routing import shortest_data_path
from src.gnet9.topology_builder import GNetBaselineBuilder


MODEL = GNetBaselineBuilder().build()
ROUTE = shortest_data_path(MODEL, "F1_01", "SRV_DATA")
TRANSIT = ROUTE[-2]
CRYPTO = "PLAN_CHANNEL_CRYPTO"
BYPASS = "PREPARE_ALTERNATE_ROUTE"


def objective(node, *, service="ftp", compliant=True, forecast=None):
    return {"target_id": node, "role": MODEL.graph.nodes[node]["role"],
            "observation_cutoff_seconds": 695.,
            "dependencies": [{"service": service, "grade": "silver", "flow_count": 1,
                              "routes": [ROUTE]}],
            "criteria": [{"metric_id": "target_resource_utilization_percent", "compliant": compliant,
                          "first_forecast_breach_seconds": forecast}]}


def game(node, objectives, *, signals=None, horizon=20, **options):
    classification = {"target_id": node, "signals": signals or {}}
    return evaluate_defense_game(MODEL, target_ids=[node], threat_pressure=.2,
                                 matrix_koopman_pressure=0., target_objectives=objectives,
                                 classifications=[classification], horizon_seconds=horizon, **options)


def test_options_have_itemized_prices_complexity_and_only_feasible_actions_enter_the_game():
    result = game(TRANSIT, [objective(TRANSIT)])
    costs = result["economics"]["costs_by_action"]
    options = result["action_options"]
    for row in options.values():
        assert 0 <= row["complexity_points"] <= 100
        assert row["applicability_ru"] and row["effect_ru"]
    review = costs["RECOMMEND_REVIEW"]
    assert sum(review["capex_items"].values()) == review["capex_points"] == 4.
    assert sum(review["opex_rate_items"].values()) == pytest.approx(.4)
    assert review["total_cost_points"] == pytest.approx(12.)
    assert all(not options[action]["applicable"] and action not in costs for action in (BYPASS, CRYPTO))
    assert {c["defender_action"] for c in result["payoff_matrix"]} == set(costs)
    assert result["recommended_action"] in costs


def test_route_plan_requires_a_physical_bypass_and_cannot_repair_the_past():
    before = tuple(MODEL.graph.edges)
    short = game(TRANSIT, [objective(TRANSIT, forecast=700)])
    plan = short["action_options"][BYPASS]
    assert plan["applicable"] and not plan["available_in_horizon"]
    assert short["long_term_action_ids"] == [BYPASS]
    assert BYPASS not in short["economics"]["costs_by_action"]
    exact = game(TRANSIT, [objective(TRANSIT, compliant=False)], horizon=plan["lead_time_seconds"])
    assert exact["action_options"][BYPASS]["available_in_horizon"]
    evidence = plan["evidence"][0]
    assert evidence["current_route"] == ROUTE and TRANSIT not in evidence["alternative_route"]
    assert evidence["alternative_route"][0] == ROUTE[0] and evidence["alternative_route"][-1] == ROUTE[-1]
    horizon = 2 * plan["lead_time_seconds"]
    forecast_objective = objective(TRANSIT, forecast=700)
    forecast_objective["dependencies"][0]["at_risk_flows"] = [{"route": ROUTE, "horizon_seconds": horizon}]
    long = game(TRANSIT, [forecast_objective], horizon=horizon,
                sla_tiers=[{"sla_grade": "silver", "flow_count": 1, "sla_compliant_flow_count": 1}],
                forecast_horizons=[{"horizon_seconds": horizon, "metrics": {"OBS.silver_delivery_ratio": 0.}}])
    assert long["recommended_action"] == BYPASS
    assert long["action_options"][BYPASS]["available_in_horizon"]
    assert tuple(MODEL.graph.edges) == before
    for node in (ROUTE[1], ROUTE[-1]):
        isolated = game(node, [objective(node, compliant=False)])
        assert not isolated["action_options"][BYPASS]["applicable"]


def test_crypto_only_protects_exposed_transit_and_never_credits_service_availability():
    anomaly = {"invalid_prefix_origin_count": 2}
    protected = game(TRANSIT, [objective(TRANSIT, service="video_conference")], signals=anomaly)
    egress = game(TRANSIT, [objective(TRANSIT)], signals={"unusual_egress_bytes_per_second": 75000})
    other_node = game(ROUTE[-1], [objective(TRANSIT)], signals=anomaly)
    for result in (protected, egress, other_node):
        assert not result["action_options"][CRYPTO]["applicable"]
    short = game(TRANSIT, [objective(TRANSIT)], signals=anomaly)
    assert short["long_term_action_ids"] == [CRYPTO]
    horizon = 2 * short["action_options"][CRYPTO]["lead_time_seconds"]
    long = game(TRANSIT, [objective(TRANSIT)], signals=anomaly, horizon=horizon)
    assert long["recommended_action"] == CRYPTO
    silver = [{"sla_grade": "silver", "flow_count": 1, "sla_compliant_flow_count": 0}]
    result = game(TRANSIT, [objective(TRANSIT)], signals=anomaly, horizon=horizon, sla_tiers=silver)
    cells = {c["defender_action"]: c for c in result["payoff_matrix"] if c["attacker_action"] == "ESCALATE"}
    assert cells[CRYPTO]["residual_sla_deficit"] == cells["OBSERVE"]["residual_sla_deficit"] == {"silver": 1.}


def test_infrastructure_breach_alone_enables_targeted_review_and_changes_choice():
    healthy = game(TRANSIT, [objective(TRANSIT)])
    degraded = game(TRANSIT, [objective(TRANSIT, compliant=False)])
    assert degraded["recommended_action"] == "REVIEW_TARGET_CAPACITY"
    assert healthy["recommended_action"] != degraded["recommended_action"]
    assert degraded["action_options"]["REVIEW_TARGET_CAPACITY"]["evidence"][0]["target_id"] == TRANSIT


def test_target_scope_includes_server_cpu_and_observed_media_indicators_but_skips_late_points():
    server = objective("SRV_MEDIA", compliant=False)
    for metric in ("cpu_load_percent", "node_load5", "udp_in_errors_irate_5m"):
        server["criteria"][0]["metric_id"] = metric
        result = game("SRV_MEDIA", [server])
        assert result["recommended_action"] == "REVIEW_TARGET_CAPACITY"
    late = objective(TRANSIT, forecast=735)
    result = game(TRANSIT, [late], horizon=20.)
    assert not result["action_options"]["REVIEW_TARGET_CAPACITY"]["applicable"]


def test_a_bypass_of_one_router_cannot_restore_an_overloaded_server_in_the_same_episode():
    result = evaluate_defense_game(MODEL, target_ids=[TRANSIT, ROUTE[-1]], threat_pressure=.05,
        matrix_koopman_pressure=0., horizon_seconds=1200.,
        target_objectives=[objective(TRANSIT, compliant=False), objective(ROUTE[-1], compliant=False)])
    load = {c["defender_action"]: c["attacker_payoff"] for c in result["payoff_matrix"]
            if c["attacker_action"] == "ESCALATE"}
    assert load[BYPASS] == load["OBSERVE"] == 1.


def test_alternate_route_counts_distinct_clients_in_both_directions():
    obj = objective(TRANSIT, compliant=False)
    first, second = ROUTE, shortest_data_path(MODEL, "F1_02", "SRV_DATA")
    obj["dependencies"][0].update(flow_count=2, routes=[list(reversed(first)), list(reversed(second)), first])
    option = game(TRANSIT, [obj])["action_options"][BYPASS]
    evidence, = option["evidence"]
    assert evidence["covered_flow_count"] == evidence["dependent_flow_count"] == 2


def test_playbook_shows_candidate_complexity_rate_time_and_conditional_status():
    from src.gnet9.decision_dialogue import format_defense_options, describe_defense_cost
    result = game(TRANSIT, [objective(TRANSIT, compliant=False)])
    table = format_defense_options(result)
    assert "OPEX/с" in table and "600" in table and "за горизонтом" in table
    assert "предпосылки отсутствуют" in table and "72" in table
    detail = describe_defense_cost(result, "RECOMMEND_REVIEW")
    for item in ("ёмкость мониторинга", "анализ журналов", "0.4", "20 с", "12"):
        assert item in detail

def test_local_review_does_not_cover_a_silver_failure_elsewhere_or_at_another_time():
    obj = objective(TRANSIT, compliant=False)
    dep = obj["dependencies"][0]
    dep.update(assessed_flow_count=1, failed_flow_count=0, at_risk_flows=[])
    tiers = [{"sla_grade": "silver", "flow_count": 2, "sla_compliant_flow_count": 1}]
    globals_at_5 = [{"horizon_seconds": 5, "metrics": {"OBS.silver_delivery_ratio": .5}}]
    for risk_rows in ([], [{"route": ROUTE, "horizon_seconds": 10}]):
        dep["at_risk_flows"] = risk_rows
        result = game(TRANSIT, [obj], sla_tiers=tiers, forecast_horizons=globals_at_5)
        for cell in result["payoff_matrix"]:
            if cell["attacker_action"] == "ESCALATE" and cell["defender_action"] == "REVIEW_TARGET_CAPACITY":
                assert cell["residual_sla_deficit"]["silver"] == .5
    dep.update(failed_flow_count=1, at_risk_flows=[{"route": ROUTE, "horizon_seconds": 0}])
    result = game(TRANSIT, [obj], sla_tiers=tiers)
    local = next(c for c in result["payoff_matrix"] if c["attacker_action"] == "ESCALATE"
                 and c["defender_action"] == "REVIEW_TARGET_CAPACITY")
    assert local["residual_sla_deficit"]["silver"] == pytest.approx(.09)
