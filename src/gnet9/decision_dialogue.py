"""Пошаговое объяснение уже рассчитанных решений GNet9."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .constants import ACTION_DISPLAY_NAMES
from .arbitrator import TRIGGER_BANDS
from .incident_forecast import issued_incident_cases


def describe_incident_case(case):
    """Короткая запись выпуска для пошаговых журналов со ссылкой на эпизод в плане SOC."""
    interpretation = case.get("interpretation", {})
    recommendation = case.get("recommendation", {})
    end = max(case.get("horizons", []), key=lambda point: point["horizon_seconds"], default={})
    return {
        "incident_id": case.get("incident_id"), "target_ids": case.get("target_ids", []),
        "detected_time_seconds": case.get("detected_time_seconds"),
        "issued_time_seconds": case.get("issued_time_seconds"),
        "ambiguous_observation": case.get("ambiguous_observation", False),
        "classifications": [{key: row.get(key) for key in ("target_id", "kind", "technique_id")}
                            for row in interpretation.get("classifications", [])],
        "kill_chain": [{key: stage.get(key) for key in ("stage", "status", "technique_id")}
                       for stage in interpretation.get("kill_chain", [])],
        "horizon_seconds": end.get("horizon_seconds"), "final_metrics": end.get("metrics", {}),
        "primary_action_ru": recommendation.get("primary_action_ru") or next(iter(recommendation.get("steps_ru", [])), None),
    }


def describe_defense_choice(game: dict[str, Any], action: str) -> str:
    """Формулировка решения для журнала шага и сводного отчёта."""
    criterion = {
        "pure_nash": " по равновесию Нэша",
        "wald_maximin_fixed_load_scenarios": " по критерию Вальда",
    }.get(game.get("selection_mode"), "")
    message = f"Рекомендация человеку{criterion} — {ACTION_DISPLAY_NAMES.get(action, action)}."
    priority = game.get("sla_priority", {})
    ranked = [grade.title() for grade in priority.get("order", ())
              if priority.get("by_grade", {}).get(grade, {}).get("deficit") is not None]
    ordering = ("Меры сравниваются по остаточным дефицитам SLA в порядке " + " → ".join(ranked)
                + ". При равных дефицитах учитываются совокупный ущерб и стоимость меры.") if ranked else ""
    option = game.get("action_options", {}).get(action)
    details = ""
    if option:
        details = f"Сложность — {option['complexity_points']}/100. {option['effect_ru']}"
    return " ".join(filter(None, (message, game.get("selection_reason_ru"), ordering, details)))


def describe_defense_cost(game, action):
    """Показать расчёт выбранной меры, включая прежние выпуски без разбивки."""
    economics = game.get("economics", {})
    cost = economics.get("costs_by_action", {}).get(action, {})
    if cost.get("capex_points") is None or cost.get("opex_points") is None:
        return ""
    capex = f"Разовые затраты (CAPEX) — {cost['capex_points']:g}"
    capital = ", ".join(f"{key} {value:g}" for key, value in cost.get("capex_items", {}).items())
    if capital:
        capex += f" ({capital})"
    operating = f"затраты за горизонт (OPEX) — {cost['opex_points']:g}"
    horizon = cost.get("horizon_seconds", economics.get("horizon_seconds"))
    rate = cost.get("opex_points_per_second")
    if rate is not None and horizon is not None:
        operating += f" ({rate:g} балла/с × {horizon:g} с)"
    rates = ", ".join(f"{key} {value:g} балла/с" for key, value in cost.get("opex_rate_items", {}).items())
    if rates:
        operating += f", в том числе {rates}"
    total = cost.get("total_cost_points")
    tail = f". Итого {total:g} усл. ед." if total is not None else " усл. ед."
    return capex + ", " + operating + tail


def format_defense_options(game):
    """Таблица модельных альтернатив; сметы для справки доступны и до согласования."""
    options = game.get("action_options", {})
    if not options:
        return ""
    lines = ["Сравнение мер в условных баллах. Статус относится к горизонту этого прогноза.",
             "", "| Мера | Сложность /100 | CAPEX | OPEX/с | До готовности, с | Статус |",
             "|---|---:|---:|---:|---:|---|"]
    for action, row in options.items():
        status = ("предпосылки отсутствуют" if not row["applicable"] else
                  "план за горизонтом" if not row["available_in_horizon"] else
                  "выбрано" if action == game.get("recommended_action") else "доступно")
        targets = sorted({item["target_id"] for item in row.get("evidence", [])})
        if targets:
            status += " · " + ", ".join(targets)
        lines.append(f"| {ACTION_DISPLAY_NAMES.get(action, action)} | {row['complexity_points']} "
                     f"| {row['capex_points']:g} | {row['opex_points_per_second']:g} "
                     f"| {row['lead_time_seconds']:g} | {status} |")
    return "\n".join(lines)


def build_algorithm_dialogue(dynamics: dict[str, Any]) -> dict[str, Any]:
    """Объяснить результаты каждого шага, не выполняя новых расчётов защиты."""
    records: list[dict[str, Any]] = []
    for snapshot in dynamics.get("snapshots", []):
        analysis = snapshot.get("arbitrator", {}).get("analysis", {})
        koopman = snapshot.get("koopman", {})
        recommendation = snapshot.get("arbitrator", {}).get("recommendation", {})
        game = snapshot.get("arbitrator", {}).get("game_theory", {})
        hierarchy = snapshot.get("arbitrator", {}).get("critical_node_hierarchy", [])
        state_hausdorff = analysis.get("state_hausdorff", {})
        normalized_hausdorff = float(state_hausdorff.get("normalized_distance", 0.0) or 0.0)
        incident = snapshot.get("incident_forecast", {})
        horizons = incident.get("horizons", [])
        forecast_message = "Ожидание сигнала датчиков."
        if incident.get("status") == "pending":
            forecast_message = f"Сигнал на шаге {incident['detected_step']}. Прогноз последствий запланирован на следующий шаг."
        elif horizons:
            forecast_message = (f"На шаге {incident['issued_step']} выпущен прогноз последствий "
                                f"до {horizons[-1]['target_time_seconds']:g} с времени модели.")
        elif incident.get("status") == "active":
            forecast_message = "Датчики продолжают наблюдать инцидент. Прогноз по этому сигналу уже выдан."
        cases = [describe_incident_case(case) for case in issued_incident_cases(snapshot)]
        if cases and "cases" in incident:
            forecast_message = " ".join(
                f"{case['incident_id']} ({', '.join(case['target_ids'])}), горизонт {case['horizon_seconds']} с. "
                f"{case['primary_action_ru'] or ''}".strip() for case in cases)
        lyapunov_derivative = float(koopman.get("lyapunov_derivative_per_second", 0.0) or 0.0)
        selected = game.get("selected", {})
        action = game.get("recommended_action") or recommendation.get("action", "OBSERVE")
        selected_load = selected.get("attacker_action")
        top_kvu = hierarchy[0] if hierarchy else {}
        card = snapshot.get("arbitrator", {}).get("trigger_card", {})
        training = snapshot.get("training", {})
        kalman = koopman.get("kalman_filter", {})
        tiers = snapshot.get("attacks", {}).get("sla_restoration", {}).get("tiers", [])
        turns = [
            {
                "algorithm": "Нормировка и фильтр Калмана",
                "evidence": {key: kalman.get(key) for key in (
                    "applied_to_nominal_observation", "healthy_quality_observation", "process_variance", "measurement_variance")},
                "message_ru": (
                    "Обычные нормированные показатели сглажены; признаки угроз и потерь сохранены."
                    if kalman.get("applied_to_nominal_observation") is True else
                    "Сглаживание обойдено: текущие значения переданы напрямую, память исправной сети сохранена."
                    if kalman.get("applied_to_nominal_observation") is False else
                    "Данных о применении фильтра нет."
                ),
            },
            {
                "algorithm": "Хаусдорф: отличие от эталона",
                "evidence": {
                    "distance": state_hausdorff.get("distance"),
                    "normalized_distance": normalized_hausdorff,
                },
                "message_ru": (
                    "Отклонение от исходного состояния небольшое; продолжайте наблюдение."
                    if normalized_hausdorff < TRIGGER_BANDS["hausdorff"][0]
                    else "Отклонение от исходного состояния выросло; при выборе защиты учитываются и остальные наблюдения."
                ),
            },
            {
                "algorithm": "Прогноз Купмана",
                "evidence": {
                    "status": incident.get("status"),
                    "detected_step": incident.get("detected_step"),
                    "issued_step": incident.get("issued_step"),
                    "targets": incident.get("target_ids", []),
                    "horizons": horizons,
                    "cases": cases,
                    "pending_cases": incident.get("pending_cases", []),
                    "tensor_matrix_residual": koopman.get("tensor_matrix_koopman", {}).get("one_step_residual"),
                    "nominal_training": koopman.get("nominal_training"),
                },
                "message_ru": forecast_message,
            },
            {
                "algorithm": "Ляпунов",
                "evidence": {
                    "value": koopman.get("lyapunov_value"),
                    "derivative_per_second": lyapunov_derivative,
                    "remap_pressure": koopman.get("lyapunov_remap_pressure"),
                },
                "message_ru": (
                    "Мера отклонения состояния не растёт."
                    if lyapunov_derivative <= 0.0
                    else "Мера отклонения растёт; это усиливает основание для защиты."
                ),
            },
            {
                "algorithm": "Критически важные узлы",
                "evidence": top_kvu,
                "message_ru": (
                    "Не найдено сетевых устройств на путях абонентов золотого класса."
                    if not top_kvu
                    else f"Наивысший приоритет у {top_kvu.get('node_id')}: "
                    f"через него обслуживаются {top_kvu.get('gold_subscriber_count', 0)} абонентов золотого класса."
                ),
            },
            {
                "algorithm": "Выбор защитного действия",
                "evidence": {
                    "selection_mode": game.get("selection_mode"),
                    "selection_reason": game.get("selection_reason"),
                    "recommended_action": game.get("recommended_action"),
                    "sla_priority": game.get("sla_priority"),
                    "selected_load": selected_load,
                    "worst_case_load": selected_load if game.get("selection_mode") == "wald_maximin_fixed_load_scenarios" else None,
                    "scenario_multipliers": game.get("scenario_multipliers"),
                    "economics": game.get("economics"),
                    "pure_nash_equilibria": game.get("pure_nash_equilibria"),
                    "defender_payoff": selected.get("defender_payoff"),
                    "attacker_payoff": selected.get("attacker_payoff"),
                },
                "message_ru": describe_defense_choice(game, action),
            },
            {
                "algorithm": "Рекомендации человеку и качество услуг",
                "evidence": {"recommendation": recommendation, "sla_tiers": tiers},
                "message_ru": " ".join(recommendation.get("steps_ru", [])) or "Рекомендаций нет.",
            },
        ]
        records.append(
            {
                "step_index": snapshot.get("step_index"),
                "time_seconds": snapshot.get("time_seconds"),
                "turns": turns,
                "trigger_card": card,
                "training": training,
            }
        )
    return {
        "kind": "deterministic_explanatory_algorithm_trace",
        "semantics_ru": (
            "Пояснения к сравнению с эталоном, прогнозу и выбору защиты. "
            "Текст составлен из результатов расчёта и не принимает самостоятельных решений."
        ),
        "records": records,
    }


def export_algorithm_dialogue(dynamics: dict[str, Any], json_path: Path, markdown_path: Path) -> dict[str, Any]:
    """Сохранить пояснения как данные и как текст для чтения."""
    dialogue = build_algorithm_dialogue(dynamics)
    json_path.write_text(json.dumps(dialogue, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = ["# Прогноз последствий инцидента и рекомендации оператора", "", dialogue["semantics_ru"], ""]
    for record in dialogue["records"]:
        lines.extend(
            [
                f"## Шаг {record.get('step_index')} · t = {record.get('time_seconds')} с",
                "",
            ]
        )
        for turn in record["turns"]:
            lines.append(f"- **{turn['algorithm']}**: {turn['message_ru']}")
        training = record["training"]
        lines.append(f"- **Обучение**: использовано исправных переходов — {training.get('nominal_transitions', 0)}; обновление модели для следующего шага — {'да' if training.get('operator_updated') else 'нет'}.")
        card = record["trigger_card"]
        for name, label in (("hausdorff", "Хаусдорф"), ("koopman", "Купман"), ("lyapunov", "Ляпунов")):
            signal = card.get("signals", {}).get(name, {})
            if signal:
                lines.append(f"- **Диапазон {label}**: {signal['value']:.3f} — {signal['label_ru']}.")
        lines.append(f"- **Основание решения**: {card.get('reason_ru', 'нет данных')}")
        lines.append("")
    markdown_path.write_text("\n".join(lines), encoding="utf-8")
    return dialogue
