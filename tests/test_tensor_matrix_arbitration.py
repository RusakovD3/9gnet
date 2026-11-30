from src.gnet9.dynamics import DynamicsConfig, _tensor_state_snapshot, simulate_stationary_dynamics
from src.gnet9.attacks import attack_catalog
from src.gnet9.arbitrator import evaluate_defense_game
from src.gnet9.tensor_matrix import (
    TensorKroneckerKoopman,
    build_tensor_matrix_view,
    materialize_kronecker_operator,
)
from src.gnet9.topology_builder import GNetBaselineBuilder


MODEL = GNetBaselineBuilder().build()


def test_every_tensor_is_preserved_in_named_level_matrix() -> None:
    tensor_state = _tensor_state_snapshot(MODEL)
    matrices = build_tensor_matrix_view(tensor_state)
    l1 = matrices.matrices["L1"]
    assert l1.values.shape == (tensor_state["counts"]["L1"], 11)
    assert "authentication_failure_rate_per_second" in l1.metric_names
    assert l1.entity_ids[0].startswith("node:")
    assert sum(matrix.values.size for matrix in matrices.matrices.values()) > 0


def test_factorised_kronecker_channel_matches_dense_numpy_kron_for_t0() -> None:
    matrices = build_tensor_matrix_view(_tensor_state_snapshot(MODEL))
    channel = TensorKroneckerKoopman.from_reference(matrices)
    report = channel.analyze(matrices, verify_dense=True)
    dense = materialize_kronecker_operator(
        channel.level_operator,
        channel.feature_operator,
    )
    assert dense.shape == (report["state_dimension"], report["state_dimension"])
    assert report["numpy_kron_used_for_small_state_equivalence_check"] is True
    assert report["dense_equivalence_max_abs_error"] == 0.0
    assert report["factorised_parameter_count"] < report["dense_equivalent_parameter_count"]


def test_arbitrator_compares_games_after_detection_and_records_operator_action() -> None:
    dynamics = simulate_stationary_dynamics(
        MODEL,
        DynamicsConfig(
            step_count=3,
            snapshot_detail="summary",
            packet_detail="summary",
            attack_scenario="mitre-demo",
        ),
    )
    snapshot = dynamics["snapshots"][-1]
    pending = dynamics["snapshots"][2]
    assert pending["incident_forecast"]["status"] == "pending" and not pending["incident_forecast"]["horizons"]
    assert "game_theory" not in pending["arbitrator"]
    hierarchy = snapshot["arbitrator"]["critical_node_hierarchy"]
    assert hierarchy
    assert hierarchy[0]["gold_subscriber_count"] >= hierarchy[-1]["gold_subscriber_count"]
    assert snapshot["koopman"]["tensor_matrix_koopman"]["input"] == (
        "complete_entity_by_metric_tensor_matrices"
    )
    game = snapshot["arbitrator"]["game_theory"]
    assert game["model"] == "finite_defender_attacker_normal_form_game"
    assert game["recognized_technique_ids"] == ["T1498.001"]
    assert game["selection_mode"] == "pure_nash"
    assert game["selected"] in game["pure_nash_equilibria"]
    assert snapshot["arbitrator"]["recommendation"]["action"] == game["selected"]["defender_action"]
    assert snapshot["arbitrator"]["recommendation"]["execution_mode"] == "human_only"
    assert "remap" not in snapshot["arbitrator"]


def test_defense_game_uses_weighted_observed_sla_risk() -> None:
    # Один нарушенный Gold и один исправный Bronze дают риск 3/(3+1).
    tiers = [
        {"sla_grade": "gold", "flow_count": 1, "sla_compliant_flow_count": 0},
        {"sla_grade": "bronze", "flow_count": 1, "sla_compliant_flow_count": 1},
    ]
    game = evaluate_defense_game(MODEL, target_ids=[], threat_pressure=.2,
                                 matrix_koopman_pressure=0., sla_tiers=tiers)
    assert game["observed_sla_risk"] == .75
    assert game["threat_pressure"] == .75


def test_reference_scenarios_select_best_worst_case_and_separate_service_priority():
    from src.gnet9.koopman import _sla_restoration_plan

    tiers = [{"sla_grade": grade, "flow_count": count, "sla_compliant_flow_count": 0,
              "affected_flow_count": count} for grade, count in (("bronze", 100), ("gold", 1), ("silver", 50))]
    plan = _sla_restoration_plan({"sla_restoration": {"tiers": tiers}})
    assert [(tier["sla_grade"], tier["affected_flow_count"]) for tier in plan["tiers"]] == [
        ("gold", 1), ("silver", 50), ("bronze", 100)]
    game = evaluate_defense_game(MODEL, target_ids=["C1"], threat_pressure=1, matrix_koopman_pressure=0)
    assert game["scenario_multipliers"] == {"MAINTAIN": 0.72, "ESCALATE": 1.0, "DISTRIBUTE": 0.88}
    assert game["selected"]["attacker_action"] == "ESCALATE"
    assert game["selected"]["defender_payoff"] == max(game["wald_maximin"]["worst_payoff_by_action"].values())


def test_priority_uses_the_worst_issued_sla_and_assigns_shared_protection_to_gold_first():
    # Один из десяти Gold и пять из десяти Silver могут нарушить SLA; у Bronze уже десять нарушений.
    tiers = [{"sla_grade": grade, "flow_count": 10, "sla_compliant_flow_count": passed}
             for grade, passed in (("bronze", 0), ("silver", 10), ("gold", 10))]
    forecast = [{"horizon_seconds": h, "metrics": {"OBS.gold_sla_compliance_ratio": gold,
                 "OBS.silver_delivery_ratio": silver, "OBS.bronze_delivery_ratio": 0.}}
                for h, gold, silver in ((20, .9, .7), (5, 1., .8), (10, .9, .5))]
    game = evaluate_defense_game(MODEL, target_ids=["C1"], threat_pressure=.2, matrix_koopman_pressure=0,
                                 sla_tiers=tiers, forecast_horizons=forecast)
    priority = game["sla_priority"]
    assert priority["first_at_risk"] == "gold" and priority["gold_path_target_ids"] == ["C1"]
    assert priority["by_grade"]["gold"]["forecast_minimum_horizon_seconds"] == 10
    assert priority["by_grade"]["bronze"]["deficit"] == 1.
    cell = next(c for c in game["payoff_matrix"] if c["defender_action"] == "VERIFY_INCIDENT"
                and c["attacker_action"] == "ESCALATE")
    # 12% от 16 потоков = 1,92. Весь Gold и ещё 0,92 потока Silver укладываются в этот объём.
    assert cell["residual_sla_deficit"] == {"gold": 0., "silver": .408, "bronze": 1.}


def test_later_bronze_losses_cannot_increase_protection_available_to_gold_at_five_seconds():
    tiers = [{"sla_grade": grade, "flow_count": n, "sla_compliant_flow_count": n}
             for grade, n in (("gold", 1), ("bronze", 100))]
    forecast = [{"horizon_seconds": t, "metrics": {"OBS.gold_sla_compliance_ratio": g,
                 "OBS.bronze_delivery_ratio": b}} for t, g, b in ((5, 0., 1.), (20, 1., 0.))]
    game = evaluate_defense_game(MODEL, target_ids=[], threat_pressure=1, matrix_koopman_pressure=0,
                                 sla_tiers=tiers, forecast_horizons=forecast)
    cell = next(c for c in game["payoff_matrix"] if c["defender_action"] == "VERIFY_INCIDENT"
                and c["attacker_action"] == "ESCALATE")
    # В каждый из двух моментов под риском ровно один класс. Защищается 12% его объёма.
    assert cell["residual_sla_deficit"] == {"gold": .88, "bronze": .88}


def test_priority_excludes_unassessed_classes_and_forecasts_outside_the_decision_horizon():
    tiers = [{"sla_grade": "silver", "flow_count": 4, "sla_compliant_flow_count": 4},
             {"sla_grade": "gold", "flow_count": 0, "sla_compliant_flow_count": 0}]
    forecast = [{"horizon_seconds": h, "metrics": {"OBS.gold_sla_compliance_ratio": 0.,
                 "OBS.bronze_delivery_ratio": 0., "OBS.silver_delivery_ratio": value}}
                for h, value in ((0, 0.), (5, .75), (25, 0.))]
    game = evaluate_defense_game(MODEL, target_ids=[], threat_pressure=0., matrix_koopman_pressure=0.,
                                 sla_tiers=tiers, forecast_horizons=forecast, horizon_seconds=20.)
    priority = game["sla_priority"]
    assert priority["first_at_risk"] == "silver"
    assert priority["by_grade"]["silver"]["deficit"] == .25
    assert all(priority["by_grade"][grade]["deficit"] is None for grade in ("gold", "bronze"))
    assert all(set(cell["residual_sla_deficit"]) == {"silver"} for cell in game["payoff_matrix"])


def test_attack_catalog_binds_vvh_tth_to_target_capacity_profile() -> None:
    catalog = attack_catalog(MODEL, "mitre-demo")
    c1 = next(item for item in catalog if item["target_id"] == "C1")
    subscriber = next(item for item in catalog if item["target_id"] == "M1_01")
    assert c1["target_device_context"]["profile_name"] == "NCS5501_CORE"
    assert subscriber["target_device_context"]["binding"] == (
        "subscriber_target_inherits_home_access_profile"
    )
