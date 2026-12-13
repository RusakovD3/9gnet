"""L7 arbitrator analysis over G-Net tensor state.

The arbitrator does not own topology construction or time stepping. It receives
tensor snapshots from `dynamics.py`, reduces them to stable metrics and prepares
Koopman/DMD and Lyapunov diagnostics for a human operator.
"""

from __future__ import annotations

from typing import Any
import math

from .attacks import MITRE_TACTICS_BY_TECHNIQUE
from .constants import SLA_COMPLIANCE_METRICS, SLA_PRIORITY_ORDER
from .defense_options import OPTIONS, defense_context, option_estimates
from .l1_d0sl import measured_sla_ratios, measured_tier_compliance, sla_flow_count, weighted_sla_compliance
from .models import NetworkModel, StateTensor


# Keep the observed set intentionally small: these metrics are enough for a
# readable security diagnostic and a compact state vector for time-series math.
ARBITRATOR_OBSERVED_METRICS = {
    "L1": ("sla_margin", "traffic_intensity_rho"),
    "L2": ("cpu_load_percent", "ram_load_percent", "stability_margin"),
    "EDGE": ("loss_probability", "stability_margin", "utilization"),
    "L8": ("terrain_risk",),
    "L7": (
        "gold_threat_minimum_distance_ms",
        "lyapunov_value",
        "lyapunov_delta",
        "koopman_residual",
        "remap_pressure",
    ),
}

STATE_VECTOR_METRICS = (
    ("L1", "sla_margin", "min"),
    ("L1", "traffic_intensity_rho", "mean"),
    ("L2", "cpu_load_percent", "max"),
    ("L2", "ram_load_percent", "max"),
    ("L2", "stability_margin", "min"),
    ("EDGE", "loss_probability", "max"),
    ("EDGE", "stability_margin", "min"),
    ("EDGE", "utilization", "mean"),
    ("L8", "terrain_risk", "max"),
    ("L7", "gold_threat_minimum_distance_ms", "mean"),
    ("L7", "koopman_residual", "mean"),
    ("L7", "remap_pressure", "mean"),
)


TRIGGER_BANDS = {
    "hausdorff": (0.25, 0.50, 0.75),
    "koopman": (0.25, 0.35, 0.70),
    "lyapunov": (0.20, 0.60, 0.85),
    "decision": (0.20, 0.50, 0.75),
}
STATE_NAMES = ("normal", "watch", "alert", "critical")
STATE_LABELS = ("норма", "наблюдение", "защита", "срочная защита")
THREAT_CONTROLS = {
    "dos": ["rate_limit_attack_traffic", "review_gold_service_impact"],
    "ddos": ["rate_limit_attack_traffic", "review_gold_service_impact", "review_upstream_protection"],
    "syn_flood": ["enable_syn_protection", "protect_endpoint_queue"],
    "dns_flood": ["review_dns_request_limits", "review_dns_service_logs"],
    "dhcp_flood": ["review_address_assignment_service_telemetry"],
    "application_flood": ["review_expensive_request_limits", "review_application_cpu_budget"],
    "brute_force": ["enforce_account_lockout_policy", "review_failed_authentication_events"],
    "power_attack": ["check_power_domain", "check_energy_reserve"],
    "bgp_hijack": ["review_prefix_origin_validation"],
    "privilege_escalation": ["review_endpoint_privilege_audit"],
    "network_discovery": ["review_service_connection_logs"],
    "user_execution": ["correlate_user_and_process_events"],
    "exfiltration": ["review_egress_and_channel_evidence"],
    "mobile_network_dos": ["compare_mobile_connectivity_and_coverage"],
}


def trigger_state(value: float, signal: str) -> dict[str, Any]:
    """Назвать диапазон, сохранив исходное число и точные границы."""
    if not math.isfinite(value) or value < 0.0:
        raise ValueError("Оценка состояния должна быть конечным неотрицательным числом")
    bounds = TRIGGER_BANDS[signal]
    index = sum(value >= bound for bound in bounds)
    return {
        "value": value, "state": STATE_NAMES[index], "label_ru": STATE_LABELS[index],
        "lower_inclusive": 0.0 if index == 0 else bounds[index - 1],
        "upper_exclusive": bounds[index] if index < 3 else None,
    }


def build_trigger_card(
    *, hausdorff: float, risk: float, lyapunov_pressure: float,
    decision_pressure: float, confirmed: bool, attack_kind: str,
    source_confirmed: bool,
) -> dict[str, Any]:
    """Карта состояния объясняет срочность проверки человеком."""
    signals = {
        "hausdorff": trigger_state(hausdorff, "hausdorff"),
        "koopman": trigger_state(risk, "koopman"),
        "lyapunov": trigger_state(lyapunov_pressure, "lyapunov"),
        "decision": trigger_state(decision_pressure, "decision"),
    }
    controls = sorted({control for kind in attack_kind.split("+") for control in THREAT_CONTROLS.get(kind, [])})
    # Порог срочности рекомендации сохраняет границу > 0,20. Одиночное
    # отклонение любого расчёта не подтверждает источник или класс угрозы.
    observe_limit, protection_limit, emergency_limit = TRIGGER_BANDS["decision"]
    if decision_pressure <= observe_limit:
        action, stage = "OBSERVE", "observe"
    elif not confirmed:
        action, stage = "VERIFY_INCIDENT", "confirm_observation"
    else:
        action = "RECOMMEND_REVIEW"
        stage = "prepare" if decision_pressure < protection_limit else "protect" if decision_pressure < emergency_limit else "emergency"
    if source_confirmed and confirmed and stage == "emergency" and set(attack_kind.split("+")) & {"dos", "ddos", "syn_flood", "dns_flood", "application_flood"}:
        controls.append("review_confirmed_attack_sources")
    return {
        "signals": signals, "attack_kind": attack_kind, "confirmed": confirmed,
        "action": action, "response_stage": stage, "controls": controls if confirmed else [],
        "source_confirmed": source_confirmed,
        "execution_mode": "human_only",
        "reason_ru": (
            "Продолжайте наблюдение за показателями безопасности." if action == "OBSERVE" else
            "Сигнал требует повторного наблюдения и проверки человеком." if not confirmed else
            f"Есть подтверждённые признаки угрозы; срочность рекомендации: {signals['decision']['label_ru']}."
        ),
    }


def build_arbitrator_view(
    model: NetworkModel,
    tensor_state: dict[str, Any],
    *,
    observation: dict[str, Any] | None = None,
    state_hausdorff: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Return L7 mathematical diagnostics without a network-control decision."""
    full_aggregates = level_metric_aggregates(tensor_state, observed_only=False)
    aggregates = {
        level: {"tensor_count": row["tensor_count"],
                "metrics": {name: values for name, values in row["metrics"].items()
                            if name in ARBITRATOR_OBSERVED_METRICS.get(level, ())}}
        for level, row in full_aggregates.items()
    }
    l7_tensor = model.graph.nodes["ARB"].get("tensor") if "ARB" in model.graph.nodes else None
    l7_metrics = tensor_metrics(l7_tensor) if isinstance(l7_tensor, StateTensor) else {}
    observation = observation or {}
    state_hausdorff = state_hausdorff or {}
    attack_signals = _attack_signals(observation)
    remap_pressure = remap_pressure_from_tensors(
        aggregates,
        l7_metrics,
        attack_pressure=attack_signals["attack_pressure"],
        state_hausdorff_drift=float(state_hausdorff.get("normalized_distance", 0.0)),
    )
    lyapunov_value = lyapunov_value_from_tensors(aggregates, l7_metrics, remap_pressure)
    koopman_residual = koopman_residual_from_tensors(aggregates, l7_metrics, remap_pressure)
    state_vector = build_state_vector(
        full_aggregates,
        observation=observation,
        state_hausdorff=state_hausdorff,
    )

    return {
        "node_id": "ARB",
        "input_tensor_counts": tensor_state["counts"],
        "level_metric_aggregates": aggregates,
        "state_vector": state_vector,
        "analysis": {
            "gold_threat_minimum_distance_ms": l7_metrics.get(
                "gold_threat_minimum_distance_ms",
                0.0,
            ),
            "lyapunov_value": lyapunov_value,
            "lyapunov_delta": l7_metrics.get("lyapunov_delta", 0.0),
            "koopman_residual": koopman_residual,
            "remap_pressure": remap_pressure,
            "decision_confidence": decision_confidence(remap_pressure, l7_metrics),
            "state_hausdorff": state_hausdorff,
            **attack_signals,
        },
        "critical_node_hierarchy": critical_node_hierarchy(model),
        "observations": observation,

    }


def critical_node_hierarchy(model: NetworkModel, *, limit: int = 12) -> list[dict[str, Any]]:
    """Return the ranked L2 КВУ view used by the arbitrator and UI.

    It intentionally reads the hierarchy prepared by ``mark_critical_nodes``
    instead of recalculating routes in the control loop.
    """
    rows = []
    for node_id, attrs in model.graph.nodes(data=True):
        protection = attrs.get("critical_protection", {})
        if attrs.get("level") != "L2" or protection.get("kvu_rank") is None:
            continue
        rows.append(
            {
                "node_id": node_id,
                "role": attrs.get("role"),
                "kvu_rank": int(protection["kvu_rank"]),
                "kvu_tier": protection.get("kvu_tier"),
                "is_kvu": bool(protection.get("is_kvu")),
                "gold_subscriber_count": int(protection.get("gold_subscriber_count", 0)),
                "direct_gold_subscriber_count": int(protection.get("direct_gold_subscriber_count", 0)),
                "gold_transit_flow_count": int(protection.get("gold_transit_flow_count", 0)),
            }
        )
    return sorted(rows, key=lambda row: (row["kvu_rank"], row["node_id"]))[:limit]


def _sla_priority_at_issue(tiers, horizons, horizon_seconds):
    """Сопоставить учтённые потоки с основной траекторией, доступной при выдаче."""
    by_grade = {}
    complete_tiers = []
    exposed_by_time = {}
    rows = {row["sla_grade"]: row for row in tiers if row.get("sla_grade") in SLA_COMPLIANCE_METRICS}
    for grade, metric in SLA_COMPLIANCE_METRICS.items():
        row = rows.get(grade, {})
        count = sla_flow_count(row.get("flow_count"))
        observed = measured_tier_compliance(row)
        minimum = None
        when = None
        if count:
            curve = {}
            for point in horizons:
                seconds = point["horizon_seconds"]
                value = point["metrics"].get(metric)
                if (0 < seconds <= horizon_seconds and isinstance(value, (float, int))
                        and not isinstance(value, bool) and 0 <= value <= 1):
                    curve[seconds] = min(value, curve.get(seconds, value))
            if curve:
                minimum, when = min((value, seconds) for seconds, value in curve.items())
            if observed is not None:
                curve[0] = observed
                complete_tiers.append(row)
            for seconds, ratio in curve.items():
                exposed_by_time.setdefault(seconds, {})[grade] = count * (1.0 - ratio)
        available = [value for value in (observed, minimum) if value is not None]
        by_grade[grade] = {
            "flow_count": count, "observed_compliance": observed,
            "forecast_minimum_compliance": minimum, "forecast_minimum_horizon_seconds": when,
            "deficit": round(1.0 - min(available), 12) if available else None,
        }
    first_at_risk = next((grade for grade in SLA_PRIORITY_ORDER if by_grade[grade]["deficit"]), None)
    priority = {"order": list(SLA_PRIORITY_ORDER), "first_at_risk": first_at_risk, "by_grade": by_grade}
    return priority, exposed_by_time, weighted_sla_compliance(complete_tiers)


def _residual_sla_deficit(by_grade, exposed_by_time, multiplier, effectiveness, *, lead_seconds=0., coverage=None):
    """В каждом отсчёте распределить эффект по приоритету, затем взять худшую долю класса."""
    worst = {}
    for seconds, exposed in exposed_by_time.items():
        eligible = exposed
        if coverage is not None:
            at_risk = coverage.get(seconds, {})
            eligible = {grade: min(loss, at_risk.get(grade, 0)) for grade, loss in exposed.items()}
        effect = effectiveness if seconds >= lead_seconds else 0.
        remaining_capacity = effect * math.fsum(eligible.values()) * multiplier
        for grade in SLA_PRIORITY_ORDER:
            if grade in exposed:
                loss = exposed[grade] * multiplier
                covered = min(remaining_capacity, eligible[grade] * multiplier)
                remaining_capacity -= covered
                residual = (loss - covered) / by_grade[grade]["flow_count"]
                worst[grade] = max(worst.get(grade, 0.), residual)
    return {grade: round(value, 12) for grade, value in worst.items()}


def evaluate_defense_game(
    model: NetworkModel,
    *,
    target_ids: list[str],
    threat_pressure: float,
    matrix_koopman_pressure: float,
    sla_tiers: list[dict[str, Any]] | None = None,
    forecast_horizons: list[dict[str, Any]] | None = None,
    classifications: list[dict[str, Any]] | None = None,
    target_objectives: list[dict[str, Any]] | None = None,
    horizon_seconds: float = 20.0,
) -> dict[str, Any]:
    """Вычесть CAPEX и OPEX за горизонт из выигрыша при трёх нагрузках.

    CAPEX — разовая стоимость дополнительной ёмкости средств мониторинга,
    OPEX — работа аналитика и эксплуатация за секунду модельного времени.
    Пример для RECOMMEND_REVIEW за 20 с: (4 + 0,40 × 20) / 100 = 0,12.
    """
    if not math.isfinite(horizon_seconds) or horizon_seconds <= 0:
        raise ValueError("Горизонт оценки затрат должен быть положительным и конечным")
    hierarchy = critical_node_hierarchy(model, limit=100)
    max_gold = max((row["gold_subscriber_count"] for row in hierarchy), default=0)
    target_rows = []
    gold_paths = {}
    for target_id in target_ids:
        attrs = model.graph.nodes[target_id] if target_id in model.graph else {}
        protection = attrs.get("critical_protection", {})
        # Один поток может одновременно учитываться как транзитный и обслуживаемый.
        gold_flows = max(protection.get("gold_transit_flow_count", 0), protection.get("gold_service_flow_count", 0),
                         int(attrs.get("level") == "L1" and attrs.get("sla_grade") == "gold"))
        if gold_flows:
            gold_paths[target_id] = gold_flows
        target_rows.append(
            {
                "target_id": target_id,
                "gold_subscriber_count": int(protection.get("gold_subscriber_count", 0)),
                "gold_transit_flow_count": int(protection.get("gold_transit_flow_count", 0)),
                "critical_involvement_coefficient": float(
                    protection.get("critical_involvement_coefficient", 0.0)
                ),
                "kvu_rank": protection.get("kvu_rank"),
            }
        )
    target_criticality = max(
        (
            max(
                row["gold_subscriber_count"] / max(max_gold, 1),
                row["critical_involvement_coefficient"],
            )
            for row in target_rows
        ),
        default=(0.25 if hierarchy else 0.0),
    )
    target_criticality = min(1.0, max(0.0, target_criticality))
    priority, exposed, compliance = _sla_priority_at_issue(sla_tiers or [], forecast_horizons or [], horizon_seconds)
    priority["gold_path_target_ids"] = sorted(gold_paths, key=lambda target: (-gold_paths[target], target))
    sla_risk = 1.0 - compliance if compliance is not None else None
    effective_threat = min(
        1.0,
        max(float(threat_pressure), 0.35 * float(matrix_koopman_pressure), sla_risk or 0.0),
    )
    budget_points = 100.0
    context, risk_by_node, coverage = defense_context(
        model, target_ids, classifications or [], target_objectives or [], horizon_seconds)
    bypass_fractions = {row["target_id"]: row["covered_flow_count"] / max(1, row["dependent_flow_count"])
                        for row in context["PREPARE_ALTERNATE_ROUTE"][0]}
    options, costs = option_estimates(context, horizon_seconds, budget_points)
    # Относительная цена риска конфиденциальности в сценарии наблюдаемой аномалии
    # происхождения префикса на пути открытого протокола; экспертное допущение.
    channel_risk = .75 if options["PLAN_CHANNEL_CRYPTO"]["applicable"] else 0.
    operational_risk = effective_threat * (0.25 + 0.75 * target_criticality)
    attacker_actions = (("MAINTAIN", 0.72), ("ESCALATE", 1.00), ("DISTRIBUTE", 0.88))
    matrix: list[dict[str, Any]] = []
    for defense_name, cost in costs.items():
        option = OPTIONS[defense_name]
        specialized = defense_name in coverage or defense_name == "PLAN_CHANNEL_CRYPTO"
        general_effect = 0. if specialized else option.effect
        resource_effect = option.effect if defense_name in coverage else general_effect
        resource_residual = max((
            risk * (1. - resource_effect * (bypass_fractions.get(node, 0.) if defense_name == "PREPARE_ALTERNATE_ROUTE" else 1.))
            for node, risk in risk_by_node.items()), default=0.)
        channel_effect = option.effect if defense_name == "PLAN_CHANNEL_CRYPTO" else general_effect
        service_effect = 0. if defense_name == "PLAN_CHANNEL_CRYPTO" else option.effect
        # Один ущерб может быть виден на нескольких уровнях. Для выигрыша берём
        # наибольший остаточный риск к концу горизонта, не суммируя эти оценки.
        residual = max(operational_risk * (1. - general_effect),
                       resource_residual, channel_risk * (1. - channel_effect))
        for attack_name, attack_multiplier in attacker_actions:
            damage = min(1., residual * attack_multiplier)
            action_cost = cost["normalized_cost"]
            matrix.append(
                {
                    "defender_action": defense_name,
                    "attacker_action": attack_name,
                    "defender_payoff": round(1.0 - damage - action_cost, 6),
                    "attacker_payoff": round(damage, 6),
                    "residual_sla_deficit": _residual_sla_deficit(priority["by_grade"], exposed,
                                                                 attack_multiplier, service_effect,
                                                                 lead_seconds=option.lead_seconds,
                                                                 coverage=coverage.get(defense_name)),
                }
            )

    return {
        "model": "finite_defender_attacker_normal_form_game",
        "semantics_ru": (
            "Арбитр сравнивает остаточные доли нарушений по очереди для Gold, Silver и Bronze. "
            "При равенстве сравнивает выигрыш с учётом ущерба и затрат. Для единой распознанной "
            "техники выбирает чистое равновесие Нэша, если оно есть. В остальных случаях выбирает "
            "лучшую гарантию по Вальду."
        ),
        "sla_priority": priority,
        "scenario_multipliers": dict(attacker_actions),
        "assumed_effectiveness_by_action": {name: OPTIONS[name].effect for name in costs},
        "action_options": options,
        "long_term_action_ids": [name for name, row in options.items()
                                 if row["applicable"] and not row["available_in_horizon"]],
        "infrastructure_risk": max(risk_by_node.values(), default=0.),
        "infrastructure_risk_by_target": risk_by_node,
        "local_sla_coverage_by_action": {action: [{"horizon_seconds": seconds, "at_risk_flows_by_grade": grades}
                                                  for seconds, grades in sorted(by_time.items())]
                                         for action, by_time in coverage.items()},
        "channel_confidentiality_risk": channel_risk,
        "risk_semantics_ru": "Риск узла — максимальная по узлам доля оценённых ресурсных показателей "
                             "с текущим или ожидаемым нарушением. Риск раскрытия данных на открытом "
                             "канале при аномалии префикса принят равным 0,75. Выигрыш учитывает "
                             "наибольший остаточный риск на конец горизонта.",
        "economics": {
            "horizon_seconds": horizon_seconds, "unit": "model_cost_points",
            "budget_points": budget_points, "costs_by_action": costs,
            "assumption_ru": "Сложность от 0 до 100, сроки, стоимость и доля снижения риска заданы "
                             "для условного сравнения после согласования человеком. CAPEX учитывается один раз, "
                             "OPEX — по ставке за секунду горизонта. Фактическое внедрение и его результат не моделируются.",
        },
        "target_rows": target_rows,
        "target_criticality": round(target_criticality, 6),
        "threat_pressure": round(effective_threat, 6),
        "observed_sla_risk": round(sla_risk, 6) if sla_risk is not None else None,
        "matrix_koopman_pressure": round(float(matrix_koopman_pressure), 6),
        "payoff_matrix": matrix,
        **_solve_defense_game(matrix, {name: row["total_cost_points"] for name, row in costs.items()},
                              target_ids=target_ids, classifications=classifications or []),
    }


def _solve_defense_game(matrix: list[dict[str, Any]], costs: dict[str, float], *,
                        target_ids: list[str], classifications: list[dict[str, Any]]) -> dict[str, Any]:
    """Решить конечную биматричную игру по таблице выигрышей и измеренным классификациям."""
    grades = [grade for grade in SLA_PRIORITY_ORDER if grade in matrix[0].get("residual_sla_deficit", {})]

    def defender_rank(cell):
        """Меньший кортеж лучше. После дефицитов SLA сравнивается выигрыш с учётом цены."""
        deficits = cell.get("residual_sla_deficit", {})
        return tuple(deficits[grade] for grade in grades) + (-cell["defender_payoff"],)

    # Оба участника сравнивают исходы при фиксированном выборе другого участника.
    scenarios = {cell["attacker_action"] for cell in matrix}
    defender_best = {scenario: min(defender_rank(cell) for cell in matrix if cell["attacker_action"] == scenario)
                     for scenario in scenarios}
    # При равенстве худших исходов Вальда выбирается первый код сценария.
    ordered = sorted(matrix, key=lambda cell: cell["attacker_action"])
    by_action = {action: [cell for cell in ordered if cell["defender_action"] == action] for action in costs}
    attacker_best = {action: max(cell["attacker_payoff"] for cell in outcomes) for action, outcomes in by_action.items()}
    pure_equilibria = [cell for cell in matrix if defender_rank(cell) == defender_best[cell["attacker_action"]]
                       and cell["attacker_payoff"] == attacker_best[cell["defender_action"]]]
    worst_outcomes = {action: max(outcomes, key=defender_rank) for action, outcomes in by_action.items()}
    wald_action = min(costs, key=lambda action: (defender_rank(worst_outcomes[action]), costs[action], action))
    # Скалярный минимакс потерь сравнивает наихудшие денежно-рисковые выигрыши каждой меры.
    worst_case = {action: min(cell["defender_payoff"] for cell in outcomes) for action, outcomes in by_action.items()}
    minimax_action = min(costs, key=lambda action: (-worst_case[action], costs[action], action))

    targets = set(target_ids)
    rows = [row for row in classifications if row.get("target_id") in targets]
    techniques = {row["technique_id"] for row in rows if row.get("technique_id") in MITRE_TACTICS_BY_TECHNIQUE}
    all_classified = (targets == {row["target_id"] for row in rows}
                      and all(row.get("technique_id") in MITRE_TACTICS_BY_TECHNIQUE for row in rows))
    if not techniques:
        reason = "unknown_technique"
        reason_ru = "По текущим наблюдениям техника MITRE не определена."
    elif len(techniques) > 1 or not all_classified:
        reason = "mixed_classifications"
        reason_ru = "У наблюдаемых сигналов разные техники или часть сигналов не классифицирована."
    elif not pure_equilibria:
        reason = "no_pure_equilibrium"
        reason_ru = "Для распознанной техники в таблице отсутствует чистое равновесие."
    else:
        reason = "recognized_technique"
        reason_ru = f"Все наблюдаемые сигналы отнесены к технике {next(iter(techniques))}."

    if reason == "recognized_technique":
        mode = "pure_nash"
        selected = min(pure_equilibria, key=lambda cell: (defender_rank(cell), costs[cell["defender_action"]],
                                                          cell["defender_action"], cell["attacker_action"]))
    else:
        mode = "wald_maximin_fixed_load_scenarios"
        selected = worst_outcomes[wald_action]
    return {
        "pure_nash_equilibria": pure_equilibria,
        "wald_maximin": {"action": wald_action, "worst_payoff_by_action": worst_case,
                         "worst_outcome_by_action": worst_outcomes},
        "minimax_loss": {
            "action": minimax_action, "value": round(1.0 - worst_case[minimax_action], 6),
            "worst_loss_by_action": {key: round(1.0 - value, 6) for key, value in worst_case.items()},
        },
        "equilibrium_found": bool(pure_equilibria),
        "selection_mode": mode, "selection_reason": reason, "selection_reason_ru": reason_ru,
        "recognized_technique_ids": sorted(techniques),
        "selected": selected,
        "recommended_action": selected["defender_action"],
    }


def level_metric_aggregates(tensor_state: dict[str, Any], *, observed_only: bool) -> dict[str, dict[str, Any]]:
    """Aggregate tensor metrics by level using min, max and mean."""
    result: dict[str, dict[str, Any]] = {}
    for level, tensors in tensor_state["by_level"].items():
        allowed_metrics = set(ARBITRATOR_OBSERVED_METRICS.get(level, ())) if observed_only else None
        metric_values: dict[str, list[float]] = {}
        for item in tensors:
            for metric_name, value in item["metrics"].items():
                if allowed_metrics is not None and metric_name not in allowed_metrics:
                    continue
                metric_values.setdefault(metric_name, []).append(float(value))

        result[level] = {
            "tensor_count": len(tensors),
            "metrics": {
                metric_name: {
                    "min": min(values),
                    "max": max(values),
                    "mean": sum(values) / len(values),
                }
                for metric_name, values in metric_values.items()
            },
        }
    return result


def build_state_vector(
    aggregates: dict[str, dict[str, Any]],
    *,
    observation: dict[str, Any] | None = None,
    state_hausdorff: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a compact numeric vector for Koopman/DMD and Lyapunov pipelines."""
    metric_names = [
        f"{level}.{metric_name}.{statistic}"
        for level, metric_name, statistic in STATE_VECTOR_METRICS
    ]
    vector = [
        aggregate_metric(aggregates, level, metric_name, statistic, 0.0)
        for level, metric_name, statistic in STATE_VECTOR_METRICS
    ]
    observation = observation or {}
    attacks = observation.get("attacks", {})
    traffic = observation.get("traffic", {})
    ratios = measured_sla_ratios(attacks)
    missing = [axis for grade, axis in SLA_COMPLIANCE_METRICS.items() if ratios[grade] is None]
    if ratios["gold"] is None:
        missing.append("OBS.gold_delivery_ratio")
    # Единицы сохраняют размерность исправного эталона; доступность хранится отдельно.
    sla_values = {grade: value if value is not None else 1.0 for grade, value in ratios.items()}
    observed_names = [
        "OBS.legitimate_loss_ratio", "OBS.legitimate_delivery_ratio",
        "OBS.gold_sla_compliance_ratio",
        "OBS.maximum_target_utilization_percent",
        "OBS.suspicious_source_count", "OBS.source_entropy_ratio",
        "OBS.scan_rate_pps", "OBS.traffic_acceleration_ratio",
        "OBS.syn_backlog_growth_ratio", "OBS.power_control_anomaly_ratio",
        "OBS.power_voltage_sag_ratio", "OBS.battery_discharge_rate_ratio",
        "OBS.target_concentration_ratio",
        "OBS.authentication_failure_rate_per_second",
        "OBS.authentication_failure_ratio", "OBS.account_lockout_pressure",
        "OBS.state_hausdorff_distance", "OBS.state_hausdorff_normalized",
        "OBS.coordinate_hausdorff_distance",
        "OBS.rerouted_gold_flow_count", "OBS.rerouted_silver_flow_count",
        "OBS.rerouted_bronze_flow_count", "OBS.isolated_flow_count",
        "OBS.service_failover_count", "OBS.route_change_ratio",
        "OBS.maximum_post_remap_utilization_percent",
        "OBS.gold_delivery_ratio", "OBS.silver_delivery_ratio", "OBS.bronze_delivery_ratio",
    ]
    observed_vector = [
        float(attacks.get("legitimate_loss_ratio", traffic.get("observed_loss_ratio", 0.0))),
        float(attacks.get("legitimate_delivery_ratio", 1.0)),
        sla_values["gold"],
        float(attacks.get("maximum_target_utilization_percent", 0.0)),
        float(attacks.get("suspicious_source_count", 0.0)),
        float(attacks.get("source_entropy_ratio", 0.0)),
        float(attacks.get("scan_rate_pps", 0.0)),
        float(attacks.get("traffic_acceleration_ratio", 0.0)),
        float(attacks.get("syn_backlog_growth_ratio", 0.0)),
        float(attacks.get("power_control_anomaly_ratio", 0.0)),
        float(attacks.get("power_voltage_sag_ratio", 0.0)),
        float(attacks.get("battery_discharge_rate_ratio", 0.0)),
        float(attacks.get("target_concentration_ratio", 0.0)),
        float(attacks.get("authentication_failure_rate_per_second", 0.0)),
        float(attacks.get("authentication_failure_ratio", 0.0)),
        float(attacks.get("account_lockout_pressure", 0.0)),
        float((state_hausdorff or {}).get("distance") or 0.0),
        float((state_hausdorff or {}).get("normalized_distance", 0.0)),
        float((state_hausdorff or {}).get("coordinate_hausdorff_distance") or 0.0),
        # Зарезервированные оси прежней схемы: управление удалено.
        0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        sla_values["gold"], sla_values["silver"], sla_values["bronze"],
    ]
    return {
        **({"unavailable_metric_names": missing} if missing else {}),
        "metric_names": metric_names + observed_names + ["OBS.normal_arrival_rate_pps",
            "OBS.dns_query_pressure_ratio", "OBS.application_work_pressure_ratio"],
        "vector": vector + observed_vector + [float(traffic.get("normal_arrival_rate_pps", 0.0)),
            float(attacks.get("dns_query_pressure_ratio", 0.0)),
            float(attacks.get("application_work_pressure_ratio", 0.0))],
    }


def remap_pressure_from_tensors(
    aggregates: dict[str, dict[str, Any]],
    l7_metrics: dict[str, float],
    *,
    attack_pressure: float = 0.0,
    state_hausdorff_drift: float = 0.0,
) -> float:
    l1_min_sla = aggregate_metric(aggregates, "L1", "sla_margin", "min", 1.0)
    l2_max_cpu = aggregate_metric(aggregates, "L2", "cpu_load_percent", "max", 0.0)
    edge_min_stability = aggregate_metric(aggregates, "EDGE", "stability_margin", "min", 1.0)
    edge_max_loss = aggregate_metric(aggregates, "EDGE", "loss_probability", "max", 0.0)
    terrain_max_risk = aggregate_metric(aggregates, "L8", "terrain_risk", "max", 0.0)
    # A non-zero state Hausdorff value records routine observed-versus-t0
    # variation as well as damage. It remains visible to the analyst and the
    # predictor, but only a material normalised divergence can independently
    # request human attention; otherwise a healthy packet snapshot would create a
    # false L7 pressure.
    state_hausdorff_remap_pressure = max(
        0.0, (state_hausdorff_drift - 0.25) / 0.75
    )

    pressures = [
        (0.60 - l1_min_sla) / 0.60,
        (l2_max_cpu - 70.0) / 30.0,
        (0.20 - edge_min_stability) / 0.20,
        (edge_max_loss - 0.003) / 0.002,
        (terrain_max_risk - 0.50) / 0.50,
        l7_metrics.get("remap_pressure", 0.0),
        attack_pressure,
        state_hausdorff_remap_pressure,
    ]
    pressure = max(0.0, min(1.0, max(pressures)))
    # Keep every positive mathematical component in the diagnostic value.  The
    # recommendation urgency has a separate threshold; diagnostics stay visible.
    return round(pressure, 6)


def _attack_signals(observation: dict[str, Any]) -> dict[str, float | None]:
    attacks = observation.get("attacks", {})
    utilization = float(attacks.get("maximum_target_utilization_percent", 0.0)) / 100.0
    loss = float(attacks.get("legitimate_loss_ratio", 0.0))
    gold_compliance = measured_sla_ratios(attacks)["gold"]
    gold_deficit = 1.0 - gold_compliance if gold_compliance is not None else 0.0
    attack_pressure = min(1.0, max(0.0, utilization, loss * 4.0, gold_deficit))
    return {
        "attack_pressure": round(attack_pressure, 6),
        "gold_sla_compliance_ratio": gold_compliance,
    }


def lyapunov_value_from_tensors(
    aggregates: dict[str, dict[str, Any]],
    l7_metrics: dict[str, float],
    remap_pressure: float,
) -> float:
    edge_mean_stability = aggregate_metric(aggregates, "EDGE", "stability_margin", "mean", 1.0)
    l1_mean_sla = aggregate_metric(aggregates, "L1", "sla_margin", "mean", 1.0)
    baseline_value = l7_metrics.get("lyapunov_value", 0.0)
    stress = (1.0 - edge_mean_stability) * 0.10 + (1.0 - l1_mean_sla) * 0.10 + remap_pressure * 0.25
    return round(baseline_value + stress, 6)


def koopman_residual_from_tensors(
    aggregates: dict[str, dict[str, Any]],
    l7_metrics: dict[str, float],
    remap_pressure: float,
) -> float:
    edge_mean_loss = aggregate_metric(aggregates, "EDGE", "loss_probability", "mean", 0.0)
    l2_mean_cpu = aggregate_metric(aggregates, "L2", "cpu_load_percent", "mean", 0.0)
    baseline_residual = l7_metrics.get("koopman_residual", 0.0)
    residual = baseline_residual + edge_mean_loss * 10.0 + max(0.0, l2_mean_cpu - 50.0) / 1000.0 + remap_pressure * 0.20
    return round(residual, 6)


def decision_confidence(remap_pressure: float, l7_metrics: dict[str, float]) -> float:
    baseline_confidence = l7_metrics.get("decision_confidence", 0.90)
    return round(max(0.0, min(1.0, baseline_confidence - remap_pressure * 0.45)), 6)


def aggregate_metric(
    aggregates: dict[str, dict[str, Any]],
    level: str,
    metric_name: str,
    statistic: str,
    default: float,
) -> float:
    metric = aggregates.get(level, {}).get("metrics", {}).get(metric_name)
    if not metric:
        return default
    return float(metric.get(statistic, default))


def tensor_metrics(tensor: StateTensor) -> dict[str, float]:
    return {
        metric_name: float(tensor.data[index[0]])
        for metric_name, index in tensor.metric_index.items()
    }
