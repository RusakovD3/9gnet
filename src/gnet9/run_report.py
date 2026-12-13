"""Краткий итог уже рассчитанного прогона, без повторных решений защиты."""

from __future__ import annotations

import json
import math
import platform
from importlib import metadata
from pathlib import Path

from .constants import (ATTACK_KIND_DISPLAY_NAMES, ATTACK_MODE_LABELS, CONSEQUENCE_METRICS,
                        DETAILED_MAP_FILES, INTENSITY_LABELS, NETWORK_MAP_FILE, RESPONSE_STAGE_DISPLAY_NAMES,
                        SLA_COMPLIANCE_METRICS, dynamics_chart_files)
from .decision_dialogue import describe_defense_choice, describe_defense_cost, format_defense_options
from .flow_details import TRAFFIC_LABELS
from .incident_analysis import observed_target_load_ranges, target_saturation
from .incident_forecast import issued_incident_cases
from .l1_d0sl import measured_sla_ratios, measured_tier_compliance
from .security_dashboard import peak_security_step
from .target_objectives import compare_target_objectives, format_target_objective
from .source_origin import format_origin


TARGET_LOAD = "OBS.maximum_target_utilization_percent"


def _number(value):
    if isinstance(value, bool) or not isinstance(value, (float, int)):
        return None
    return value if math.isfinite(value) else None


def _sla_by_class(snapshots):
    result = {grade: {"observed_steps": 0, "minimum_compliance_ratio": None,
                      "worst_step": None, "worst_time_seconds": None,
                      "compliant_flows_at_worst_step": None, "accounted_flows_at_worst_step": None,
                      "assessment_coverage_ratio_at_worst_step": None}
              for grade in ("gold", "silver", "bronze")}
    for snapshot in snapshots:
        for tier in snapshot.get("attacks", {}).get("sla_restoration", {}).get("tiers", []):
            grade = tier.get("sla_grade")
            count = _number(tier.get("flow_count"))
            compliant = _number(tier.get("sla_compliant_flow_count"))
            ratio = measured_tier_compliance(tier)
            if grade not in result or ratio is None:
                continue
            item = result[grade]
            item["observed_steps"] += 1
            if item["minimum_compliance_ratio"] is None or ratio < item["minimum_compliance_ratio"]:
                item.update(minimum_compliance_ratio=ratio, worst_step=snapshot.get("step_index"),
                    worst_time_seconds=snapshot.get("time_seconds"),
                    compliant_flows_at_worst_step=compliant, accounted_flows_at_worst_step=count,
                    assessment_coverage_ratio_at_worst_step=_number(tier.get("mean_slo_assessment_coverage_ratio")))
    return result


def _observed_metrics(snapshot):
    state = snapshot.get("state_vector", {})
    unavailable = set(state.get("unavailable_metric_names", ()))
    values = {name: value for name, value in zip(state.get("metric_names", ()), state.get("vector", ()))
              if name in CONSEQUENCE_METRICS and name not in unavailable and _number(value) is not None}
    attacks = snapshot.get("attacks", {})
    packet_source = attacks if "legitimate_packet_count" in attacks else snapshot.get("traffic", {})
    if "legitimate_packet_count" in packet_source and (_number(packet_source["legitimate_packet_count"]) or 0) <= 0:
        values.pop("OBS.legitimate_loss_ratio", None)
        values.pop("OBS.legitimate_delivery_ratio", None)
    tiers = attacks.get("sla_restoration", {}).get("tiers")
    if tiers is not None:
        ratios = measured_sla_ratios(attacks)
        for grade, name in SLA_COMPLIANCE_METRICS.items():
            if ratios[grade] is None:
                values.pop(name, None)
            elif name not in unavailable:
                values[name] = ratios[grade]
    if attacks.get("target_observations") == []:
        values.pop(TARGET_LOAD, None)
    return values


def _check_server_peak(record, observed, issue_key):
    """Границы длины начальной серии на 100% и её ошибки только внутри горизонта."""
    points = record["horizons"]
    targets = record["target_utilization_ids"]
    if len(targets) != 1 or targets[0] not in record.get("server_load_inputs", {}) or not points:
        return None
    period = points[0]["horizon_seconds"]
    predicted, measured = [], []
    for h, point in enumerate(points, start=1):
        step, time = point["target_step"], point["target_time_seconds"]
        load = _number(point["metrics"].get(TARGET_LOAD))
        if (load is None or not 0 <= load <= 100 or period <= 0 or step != issue_key[0] + h
                or not math.isclose(point["horizon_seconds"], h * period, rel_tol=0, abs_tol=1e-9)
                or not math.isclose(time - issue_key[1], h * period, rel_tol=0, abs_tol=1e-9)):
            return None
        predicted.append(load)
        bounds = observed.get((step, time), ({}, {}))[1].get(targets[0])
        measured.append(target_saturation(bounds))
    if all(saturated is None for saturated in measured) or (predicted[0] < 100. and measured[0] is not True):
        return None
    count = len(points)
    forecast = next((i for i, load in enumerate(predicted) if load < 100.), count)
    # Первый отсчёт ниже 100% мог быть пропущен. Увиденные 100% сами
    # не могут завершить серию. После первого измеренного спада серия закончена.
    possible_lengths = []
    for i, saturated in enumerate(measured):
        if saturated is not True:
            possible_lengths.append(i)
            if saturated is False:
                break
    else:
        possible_lengths.append(count)
    errors = [abs(length - forecast) for length in possible_lengths]
    return {"horizon_samples": count, "forecast_samples": forecast,
            "observed_samples_range": [possible_lengths[0], possible_lengths[-1]],
            "absolute_error_range": [min(errors), max(errors)]}


def _score_case(forecast, issue_key, observed, last_time, last_step, by_horizon, counts, compared):
    issue_metrics, issue_ranges = observed.get(issue_key, ({}, {}))
    baseline = dict(issue_metrics)
    scope = forecast.get("target_utilization_ids", issue_ranges.keys())
    issue_targets = set(scope or ())
    if issue_targets and issue_targets <= issue_ranges.keys():
        baseline[TARGET_LOAD] = max(issue_ranges[node][1] for node in issue_targets)
    else:
        baseline.pop(TARGET_LOAD, None)
    issue_matches = (issue_key in observed and _number(issue_key[0]) is not None
                     and forecast.get("issued_step", issue_key[0]) == issue_key[0]
                     and forecast.get("issued_time_seconds", issue_key[1]) == issue_key[1])
    record = {key: forecast.get(key) for key in ("incident_id", "metric_scope", "ambiguous_observation",
              "detected_step", "detected_time_seconds",
              "issued_step", "issued_time_seconds", "target_ids", "detection", "spectrum", "lyapunov_stability_factor",
              "forcing_assumption", "interpretation", "game_theory", "window", "observation_cutoff_seconds")}
    record["recommendation"] = forecast.get("recommendation", {})
    if "target_load_assumption" in forecast:
        record["target_load_assumption"] = forecast["target_load_assumption"]
    if "target_load_ranges_percent" in forecast:
        record["target_load_ranges_percent"] = forecast["target_load_ranges_percent"]
    if "server_load_inputs" in forecast:
        record["server_load_inputs"] = forecast["server_load_inputs"]
    record["target_utilization_ids"] = sorted(issue_targets)
    record["issue_observed_metrics"] = baseline if issue_matches else {}
    record["horizons"] = []
    for point in forecast.get("horizons", ()):
        horizon = point["horizon_seconds"]
        summary = by_horizon.setdefault(f"{horizon:g}", {k: 0 for k in counts} | {"metrics": {}})
        target = point["target_time_seconds"]
        future_point = (issue_matches and horizon > 0 and point["target_step"] > issue_key[0]
                        and point["target_time_seconds"] > issue_key[1]
                        and math.isclose(target - issue_key[1], horizon, rel_tol=0, abs_tol=1e-9))
        actual, target_ranges = observed.get((point["target_step"], target), ({}, {})) if future_point else ({}, {})
        censored = (future_point and last_time is not None and last_step is not None
                    and target > last_time and point["target_step"] > last_step)
        measured = {}
        predictions = {k: v for k, v in point["metrics"].items() if k in CONSEQUENCE_METRICS}
        paired = 0
        for name, predicted in predictions.items():
            metric = summary["metrics"].setdefault(name, {"count": 0, "missing_count": 0, "right_censored_count": 0,
                                                         "mae": 0.0, "persistence_mae": 0.0,
                                                         "unit": CONSEQUENCE_METRICS[name][1]})
            value = actual.get(name)
            if name == TARGET_LOAD:
                value = (max(target_ranges[node][1] for node in issue_targets)
                         if name in baseline and issue_targets <= target_ranges.keys() else None)
            if value is not None:
                measured[name] = value
            comparable = value is not None and name in baseline and _number(predicted) is not None
            paired += int(comparable)
            # Одна и та же проекция общей сети может присутствовать в нескольких планах.
            population = tuple(record["target_utilization_ids"]) if name == TARGET_LOAD else ()
            comparison = (horizon, point["target_step"], target, name, population, predicted)
            if comparison in compared:
                continue
            compared.add(comparison)
            if not comparable:
                metric["right_censored_count" if censored else "missing_count"] += 1
                continue
            metric["count"] += 1
            metric["mae"] += abs(predicted - value)
            metric["persistence_mae"] += abs(baseline[name] - value)
        status = "scored" if paired else "right_censored" if censored else "missing"
        if 0 < paired < len(predictions):
            summary["partially_scored_points"] += 1
            counts["partially_scored_points"] += 1
        summary[f"{status}_points"] += 1
        counts[f"{status}_points"] += 1
        record["horizons"].append({**point, "observed_metrics": measured, "evaluation_status": status})
    if issue_matches and TARGET_LOAD in baseline:
        peak = _check_server_peak(record, observed, issue_key)
        if peak is not None:
            record["peak_duration_check"] = peak
    return record


def evaluate_consequences(snapshots):
    """Сравнить выпущенные точки с измерением ровно в указанном шаге и времени."""
    observed = {}
    snapshots_by_step_time = {}
    for snapshot in snapshots:
        time = _number(snapshot.get("time_seconds"))
        if time is not None:
            unavailable = snapshot.get("state_vector", {}).get("unavailable_metric_names", ())
            ranges = {} if TARGET_LOAD in unavailable else observed_target_load_ranges(snapshot.get("attacks", {}))
            key = snapshot.get("step_index"), time
            observed[key] = _observed_metrics(snapshot), ranges or {}
            snapshots_by_step_time[key] = snapshot
    last_time = max((t for _, t in observed), default=None)
    last_step = max((s for s, _ in observed if _number(s) is not None), default=None)
    records = []
    by_horizon = {}
    counts = {"scored_points": 0, "right_censored_points": 0, "missing_points": 0, "partially_scored_points": 0}
    for snapshot in snapshots:
        compared = set()
        for forecast in issued_incident_cases(snapshot):
            record = _score_case(forecast, (snapshot.get("step_index"), snapshot.get("time_seconds")),
                                 observed, last_time, last_step, by_horizon, counts, compared)
            if forecast.get("target_objectives"):
                record["target_objectives"] = compare_target_objectives(forecast["target_objectives"], snapshots_by_step_time)
            records.append(record)
    for summary in by_horizon.values():
        for metric in summary["metrics"].values():
            for key in ("mae", "persistence_mae"):
                metric[key] = metric[key] / metric["count"] if metric["count"] else None
    final_observation = snapshots[-1].get("incident_forecast", {}) if snapshots else {}
    return {"issued_count": len(records), "pending_target_ids_at_end": final_observation.get("pending_target_ids", []),
            "pending_cases_at_end": final_observation.get("pending_cases", []),
            "classification_updates": [r for s in snapshots
                                       for r in s.get("incident_forecast", {}).get("classification_updates", ())],
            **counts, "by_horizon_seconds": by_horizon, "records": records}


def build_run_summary(dynamics, *, include_charts=True, detailed_output=False):
    """Сохранять отсутствие наблюдений как null, а не как успех или нулевую нагрузку."""
    snapshots = dynamics.get("snapshots", [])
    training = dynamics.get("training_summary", {})
    accepted = [snapshot for snapshot in snapshots
                if snapshot.get("koopman", {}).get("nominal_training", {}).get("transition_accepted") is True]
    acceptance_available = any("nominal_training" in snapshot.get("koopman", {}) for snapshot in snapshots)
    first_detection = next((s["step_index"] for s in snapshots
                            if s.get("incident_forecast", {}).get("status") == "pending"
                            or s.get("incident_forecast", {}).get("pending_cases")), None)
    finite_times = [time for snapshot in snapshots
                    if (time := _number(snapshot.get("time_seconds"))) is not None]
    observed_attacks = [snapshot for snapshot in snapshots if snapshot.get("attacks", {}).get("events")]
    action_snapshots = [s for s in snapshots
                        if s.get("arbitrator", {}).get("recommendation", {}).get("requires_human_action")]
    highlight = peak_security_step(action_snapshots) if action_snapshots else None
    if not detailed_output and highlight is not None:
        action_snapshots = [action_snapshots[highlight]]
        highlight = 0
    forecast = evaluate_consequences(snapshots)
    charts = dynamics_chart_files(dynamics, detailed=detailed_output)
    service = dynamics.get("service_sla_evaluation", {})
    flow_results = {}
    if detailed_output:
        flow_results["service_sla_forecast"] = {
            k: v for k, v in service.items()
            if k in {"maximum_horizon_seconds", "methods", "by_horizon_seconds", "by_service", "cases",
                     "attribution", "route_stress", "operator_alert_evaluation", "operator_rule_version"}
        }
        flow_results["service_sla_runtime"] = dynamics.get("service_sla_runtime", {})
    elif service.get("methods"):
        counts = ("hits", "onsets", "false_alarms", "censored", "onsets_in_issued_windows", "recall_in_issued_windows")
        flow_results["service_sla_forecast"] = {
            "maximum_horizon_seconds": service["maximum_horizon_seconds"],
            "methods": {method: {k: row.get(k) for k in counts} for method, row in service["methods"].items()},
            "operator_rule_version": service.get("operator_rule_version"),
            "operator_alert_evaluation": {
                h: {k: row.get(k) for k in (*counts, "precision", "recall", "by_forecast_source")}
                for h, row in service.get("operator_alert_evaluation", {}).items()},
        }
    return {
        "schema_version": 4,
        "scope": "offline_simulation_not_independent_external_validation",
        "reading_guide_ru": {
            "начать": "run_summary.md — итог и графики. detection_rules/soc_playbook.md — действия оператора.",
            "эпизод": "consequence_forecast.records содержит выпуски прогноза. incident_id связывает выпуск с плейбуком. "
                      "OBS-8-1 означает первый новый эпизод на шаге 8.",
            "сверка": "В horizons выберите срок horizon_seconds. metrics — прогноз, observed_metrics — последующее "
                      "измерение на тот же момент. Отсутствие значения означает, что сравнение недоступно.",
            "единицы": "Поля ratio выражены в долях, percent — в процентах, seconds — в секундах модели. "
                       "legitimate обозначает нормальный трафик сети — пакеты абонентских услуг.",
            "справка": "В проекте откройте doc/full_project_explanation_ru.md, раздел «Как читать обозначения JSON».",
        },
        "runtime": {"python": platform.python_version(),
                    "packages": {name: metadata.version(name) for name in ("numpy", "networkx", "matplotlib")}},
        "config": dict(dynamics.get("config", {})),
        "observation": {
            "snapshot_count": len(snapshots),
            "resource_margins": [dict(s["failure_distance"], step_index=s["step_index"], time_seconds=s["time_seconds"])
                                 for s in snapshots if "failure_distance" in s],
            "first_time_seconds": min(finite_times) if finite_times else None,
            "last_time_seconds": max(finite_times) if finite_times else None,
            "ideal_t0_ok": dynamics.get("ideal_t0", {}).get("ok"),
            "first_observed_attack_step": observed_attacks[0].get("step_index") if observed_attacks else None,
        },
        "training": {
            "accepted_transitions_before_first_detection": sum(
                1 for snapshot in accepted
                if first_detection is None or snapshot.get("step_index", 0) < first_detection)
                if acceptance_available else None,
            "accepted_transitions_total": training.get("nominal_transitions"),
            "acceptance_flags_available": acceptance_available,
            "updated_rule_applies_from_next_step": True,
        },
        "consequence_forecast": forecast,
        "sla": {
            "weighted_time_mean_ratio": _number(dynamics.get("sla_resilience", {}).get("time_mean")),
            "weighted_minimum_ratio": _number(dynamics.get("sla_resilience", {}).get("minimum")),
            "by_class": _sla_by_class(snapshots),
            "first_gold_disadvantage": dynamics.get("resilience_evaluation", {}).get("first_gold_disadvantage"),
            "worst_service": dynamics.get("service_sla_evaluation", {}).get("worst_service"),
            "accounting": "all_legitimate_flows_on_fixed_routes",
        },
        "recommendations": [
            {"step_index": snapshot.get("step_index"), "time_seconds": snapshot.get("time_seconds"),
             **snapshot["arbitrator"]["recommendation"]}
            for snapshot in action_snapshots
        ],
        "highlighted_recommendation_index": highlight,
        **flow_results,
        "operation_mode": "forecast_and_human_recommendations_only",
        "events": [
            {key: record.get(key) for key in (
                "attack_id", "kind", "attack_family", "attack_mechanism", "attack_label_ru",
                "target_id", "first_step", "last_step", "actions", "response_stages", "scope")}
            | {key: record[key] for key in ("scenario_origin", "scenario_target", "scenario_source_id", "scenario_path")
               if key in record}
            for record in dynamics.get("attack_response_evaluation", [])],
        "interpretation_ru": [
            "На шаге после сигнала Купман учитывает измеренный импульс на ближайшем интервале и рассчитывает дальнейшее свободное развитие. В JSON приведены также продолжительное воздействие и свободное восстановление.",
            "Ошибка модели и ошибка сохранения текущего значения рассчитаны на одних измерениях в исходных единицах.",
            "Пустое значение означает отсутствие измерения. Качество оценено в пределах этого прогона.",
            "Купман обучается на исправных парах. Коэффициент Ляпунова относится к выбранному оператору.",
        ],
        "files": {"step_log": "step_log.csv", "detection_rules": "detection_rules/manifest.json",
                  "soc_playbook": "detection_rules/soc_playbook.json", "operator_playbook": "detection_rules/soc_playbook.md",
                  **({"complete_result": "network_dynamics.json", "decisions": "algorithm_dialogue.md"}
                     if detailed_output else {}),
                  **({key: f"charts/{name}" for key, name in
                      (charts | {"network": NETWORK_MAP_FILE}).items()} if include_charts else {}),
                  **({key: f"charts/{name}" for key, name in DETAILED_MAP_FILES.items()}
                     if include_charts and detailed_output else {})},
    }


def _display(value, *, percent=False):
    number = _number(value)
    if number is None:
        return "нет данных"
    return f"{number * 100:.2f}%" if percent else f"{number:g}"


def _service_forecast_text(summary):
    forecast = summary["service_sla_forecast"]
    lines = ["", "## Нарушения SLA по потокам", ""]
    worst = summary["sla"]["worst_service"]
    if worst is None:
        return lines + ["Измерения критериев потоков отсутствуют."]
    service = TRAFFIC_LABELS.get(worst["service"], worst["service"])
    if worst["failed_flows"]:
        criterion = worst["criterion_at_worst"]
        lines.append(f"Худшая доля выполнения SLA у услуги «{service}» в {worst['time_seconds']} с "
                     f"составила {_display(worst['compliance_ratio'], percent=True)}. "
                     f"Нарушения у {worst['failed_flows']} из {worst['assessed_flows']} потоков. "
                     f"У потока `{criterion['flow_id']}` показатель «{criterion['label_ru']}» "
                     f"составил {_display(criterion['measured_value'])} {criterion['unit']} "
                     f"при пороге {_display(criterion['budget'])} {criterion['unit']}.")
    else:
        lines.append("Все потоки выполнили проверенные требования на каждом наблюдавшемся шаге.")
    lines += ["", "| Услуга | Минимум выполнения SLA | Время минимума, с | Первый прогноз Купмана (поток и критерий) | Выдан / ожидался, с |",
              "|---|---:|---:|---|---:|"]
    for service, row in forecast.get("by_service", {}).items():
        warning = row["first_warning"]
        description = f"`{warning['flow_id']}` · {warning['label_ru']}" if warning else "Предупреждений нет"
        timing = f"{warning['issue_time_seconds']} / {warning['target_time_seconds']}" if warning else "—"
        lines.append(f"| {TRAFFIC_LABELS.get(service, service)} "
                     f"| {_display(row['minimum_compliance_ratio'], percent=True)} "
                     f"| {row['worst_time_seconds']} | {description} | {timing} |")
    lines += ["", "Пакетная модель измеряет качество потоков на каждом шаге. При выпуске прогноза "
              "последствий на шаге после обнаружения Купман оценивает запас потока до порога SLA. "
              "Текущее нарушение учитывается только при первом наблюдаемом переходе через порог.", "",
              "| Горизонт, с | Метод | Предупреждены / начала | Ложные | Ложные / ч | Время под тревогой | Окно не проверено | Средняя ошибка момента, с¹ |",
              "|---:|---|---:|---:|---:|---:|---:|---:|"]
    method_names = {"koopman": "Купман", "persistence": "Последнее значение", "trend": "Линейный тренд"}
    for h, methods in forecast.get("by_horizon_seconds", {}).items():
        for method, row in methods.items():
            lines.append(f"| {h} | {method_names[method]} | {row['hits']} / {row['onsets']} "
                         f"| {row['false_alarms']} | {_display(row['false_alarms_per_observed_hour'])} "
                         f"| {_display(row['warning_occupancy_ratio'], percent=True)} | {row['censored']} "
                         f"| {_display(row['mean_absolute_timing_error_seconds'])} |")
    lines += ["", "¹ Среднее абсолютное расхождение прогноза и факта среди предупреждённых нарушений."]
    sources = forecast.get("methods", {}).get("koopman", {}).get("by_forecast_source", {})
    source_names = {"healthy_margin_increment": "Изменение запаса, обучение на исправных наблюдениях",
                    "shared_route_delay_translation": "Общий наклон задержки на пути с потерями",
                    "poisson_demand_delivery_koopman": "Спрос и эффективность доставки"}
    if sources:
        lines += ["", "| Источник первого предупреждения в окне | Попадания | Ложные | Исход неизвестен |",
                  "|---|---:|---:|---:|"]
        for source, counts in sources.items():
            lines.append(f"| {source_names.get(source, source)} | {counts['hits']} | "
                         f"{counts['false_alarms']} | {counts['censored']} |")
    lines += [
              "", f"Примеры ниже соответствуют окну {forecast.get('maximum_horizon_seconds', 0)} с. "
              "Нарушение того же критерия должно начаться до конца окна. "
              "Момент первого ожидаемого пересечения сравнивается с фактическим отдельно.",
              "", "| Исход прогноза Купмана | Услуга и поток | Критерий | Выдан / ожидался / начался, с |",
              "|---|---|---|---|"]
    for key, label in (("hit", "Предупреждён"), ("false_alarm", "Ложная тревога"), ("miss", "Пропущен")):
        case = forecast.get("cases", {}).get(key)
        if case is None:
            lines.append(f"| {label} | Такого случая в прогоне нет | — | — |")
            continue
        times = [case.get("issue_time_seconds"), case.get("target_time_seconds"),
                 case.get("actual_time_seconds", case.get("time_seconds"))]
        lines.append(f"| {label} | {TRAFFIC_LABELS.get(case['service'], case['service'])}, "
                     f"`{case['flow_id']}` | {case['label_ru']} | "
                     + " / ".join("—" if t is None else str(t) for t in times) + " |")
    if "service_forecast" in summary["files"]:
        lines += ["", "[График измерений, порогов и прогнозов по этим случаям](charts/service_sla_forecast.png)."]
    issued = forecast.get("operator_alert_evaluation", {})
    if issued:
        description = {
            2: "Правило учитывает изменение задержки потока, скачок показания датчика на пути и цену одного пакета.",
            3: "Прогноз учитывает очередь, спрос и потери медиапотоков. Для DNS проверяются нагрузка "
               "на сервер, число запросов и наблюдаемые тайм-ауты.",
            4: "Для прогноза битрейта проверяются средний спрос и его разброс у абонентов. "
               "Прогноз задержки учитывает очередь, прогноз тайм-аутов DNS — число запросов и тайм-аутов сервера.",
            6: "Купман учитывает общий рост потерь на нескольких ветвях, очередь и запас до порога потока. "
               "Сигналы маршрута и прогноза объединены по самому раннему пересечению.",
            5: "Общий прогноз по медиапотокам дополняет сигналы маршрута. При совпадении выбирается "
               "самое раннее пересечение порога этого потока и критерия.",
        }.get(forecast.get("operator_rule_version"), "Прежнее правило предупреждало о задержке медиапотока при потере.")
        lines += ["", description,
                  "", "| Окно зачёта, с | Предупреждены / все начала | Ложные / ч |",
                  "|---:|---:|---:|"]
        for horizon, row in issued.items():
            lines.append(f"| {horizon} | {row['hits']} / {row['onsets']} | "
                         f"{_display(row['false_alarms_per_observed_hour'])} |")
    conditional = forecast.get("route_stress", {}).get("methods", {}).get("route_stress_one_drop")
    if conditional:
        lines += ["", "По датчику на пути и счётчику потока отдельно проверяется, "
                  "нарушит ли порог ещё одна потеря при текущем спросе. "
                  f"Предупреждены {conditional['hits']} из {conditional['onsets']} начал по проверяемым "
                  f"критериям потерь, ложных тревог — {conditional['false_alarms']}, "
                  f"окон с неизвестным исходом — {conditional['censored']}."]
    runtime = summary["service_sla_runtime"]
    if runtime:
        lines += ["", f"Время вычисления прогноза на этом компьютере в среднем "
                  f"{_display(runtime['offline_compute_mean_ms'])} мс на шаг. "
                  "Доставка предупреждений оператору в опыте не измерялась."]
    return lines


def export_run_summary(dynamics, directory: Path):
    return write_run_summary(build_run_summary(dynamics), directory)


def _operator_overview(summary):
    if summary["config"].get("include_packet_simulation") is False:
        return ["Пакетный расчёт отключён. В этом режиме доступны структура сети и состояния модели."]
    lines = ["## Качество услуг", "", f"Средняя взвешенная доля выполнения SLA: {_display(summary['sla']['weighted_time_mean_ratio'], percent=True)}.",
              "", "| Класс | Худшее выполнение SLA | Шаг / время, с | Выполнили / учтены | Охват требований¹ |",
              "|---|---:|---:|---:|---:|"]
    for grade, label in (("gold", "Золотой"), ("silver", "Серебряный"), ("bronze", "Бронзовый")):
        row = summary["sla"]["by_class"][grade]
        lines.append(f"| {label} | {_display(row['minimum_compliance_ratio'], percent=True)} "
            f"| {_display(row['worst_step'])} / {_display(row.get('worst_time_seconds'))} "
            f"| {_display(row['compliant_flows_at_worst_step'])} / "
            f"{_display(row['accounted_flows_at_worst_step'])} | "
            f"{_display(row['assessment_coverage_ratio_at_worst_step'], percent=True)} |")
    lines += ["", "¹ Средняя по потокам доля обязательных требований, которые удалось проверить на указанном шаге."]
    exception = summary["sla"].get("first_gold_disadvantage")
    if exception:
        lines += ["", f"Впервые золотой класс уступил другому классу во время воздействия "
                  f"на шаге {exception['step_index']} ({exception['time_seconds']} с)."]
    lines += ["", "## Решение для оператора", ""]
    if summary["recommendations"]:
        item = summary["recommendations"][summary.get("highlighted_recommendation_index", 0)]
        stage = RESPONSE_STAGE_DISPLAY_NAMES.get(item.get("response_stage"), "проверка")
        targets = ", ".join(item.get("target_ids", ())) or "не определены"
        lines += [f"**Шаг {item['step_index']} · {item['time_seconds']} с · {stage}.** "
                  f"Наблюдаемые цели — {targets}.", ""]
        primary_action = item.get("primary_action_ru") or next(iter(item.get("steps_ru", ())), None)
        if primary_action:
            lines.append(primary_action)
        if item.get("gold_path_review_ru"):
            lines.append(item["gold_path_review_ru"])
        lines += ["", "[План действий по инцидентам](detection_rules/soc_playbook.md) · [Журнал всех шагов](step_log.csv)."]
    else:
        lines.append("Сигналов, требующих защитных действий человека, не было.")
    return lines


def write_run_summary(summary, directory: Path):
    directory.mkdir(parents=True, exist_ok=True)
    json_path, text_path = directory / "run_summary.json", directory / "run_summary.md"
    json_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    prediction, training = summary["consequence_forecast"], summary["training"]
    config = summary["config"]
    mode = config.get("attack_scenario", "не указан")
    description = ATTACK_MODE_LABELS.get(mode, mode)
    if mode in {"sequential", "overlap"} and config.get("attack_intensity") in INTENSITY_LABELS:
        description += f", интенсивность — {INTENSITY_LABELS[config['attack_intensity']]}"
    lines = ["# Итог прогона GNet9", "",
        f"Режим — {description}. "
        f"Период наблюдений: {_display(summary['observation']['first_time_seconds'])}–"
        f"{_display(summary['observation']['last_time_seconds'])} с.", ""]
    t0 = {True: "корректен", False: "проверка выявила нарушения"}.get(summary["observation"]["ideal_t0_ok"], "нет данных")
    if "normal_traffic_seed" in config and "attack_seed" in config:
        lines += [f"Начальные числа для повтора (seed). Нормальный трафик — `{config['normal_traffic_seed']}`, "
                  f"сценарий атак — `{config['attack_seed']}`.", ""]
    lines += [f"Эталон `t0` — {t0}. Снимков — {summary['observation']['snapshot_count']}. "
              f"Прогнозов последствий — {prediction['issued_count']}.", ""]
    lines += ["[Открыть план действий оператора](detection_rules/soc_playbook.md) · "
              "[Посмотреть измерения по шагам](step_log.csv)", "",
              "Нормальный трафик сети — пакеты абонентских услуг. Их доставка показывает, какая доля "
              "отправленных пакетов дошла до получателей, в том числе во время атаки.", ""]
    if "tensor" in summary:
        lines += [f"[Тензор по шагам](tensor.npz) · после чтения совпало "
                  f"{summary['tensor']['reconstructed_fraction']:.1%} записанных координат и значений.", ""]
    margins = [m for m in summary["observation"].get("resource_margins", ()) if m.get("distance") is not None]
    if margins:
        worst = min(margins, key=lambda x: x["signed_margin"])
        lines += [f"**Наименьший относительный запас ресурса** — {worst['distance']:.1%}. "
                  f"Шаг {worst['step_index']} · {worst['node_id']} · {worst['metric_id']} "
                  f"{worst['value']:.3g} при пределе {worst['limit']:g} {worst['unit']}.", ""]
    horizons = prediction["by_horizon_seconds"]
    times = sorted(horizons, key=float)
    for horizon in dict.fromkeys(times[:1] + times[-1:]):
        lines += [f"**Проверка прогноза через {horizon} с после выпуска.** "
                  "Средняя абсолютная ошибка в процентных пунктах. Базовый прогноз сохраняет последнее измерение.", "",
                  "| Показатель | Сравнимых пар | Купман, п. п. | Базовый прогноз, п. п. |", "|---|---:|---:|---:|"]
        for name, label in (("OBS.gold_sla_compliance_ratio", "Выполнение SLA Gold"),
                            ("OBS.legitimate_loss_ratio", CONSEQUENCE_METRICS["OBS.legitimate_loss_ratio"][0])):
            row = horizons[horizon]["metrics"].get(name, {})
            count = row.get("count", 0)
            errors = [f"{100 * row[k]:.2f}" if count else "—" for k in ("mae", "persistence_mae")]
            lines.append(f"| {label} | {count} | {errors[0]} | {errors[1]} |")
        lines.append("")
    overview_links = [f"[{label}]({summary['files'][key]})"
                      for key, label in (("overview", "Потери, доставка и SLA"), ("network", "Карта сети"))
                      if key in summary["files"]]
    if overview_links:
        lines += [" · ".join(overview_links), ""]
    lines += _operator_overview(summary)
    lines += ["", "## Последствия обнаруженных инцидентов", ""]
    if not prediction["issued_count"]:
        lines.append("За время наблюдения прогноз последствий не выпущен.")
    else:
        lines += [f"Выпущено прогнозов — {prediction['issued_count']}. "
                  f"В {prediction['scored_points']} прогнозных точках есть измерение для сравнения, "
                  f"из них в {_display(prediction.get('partially_scored_points'))} — только по части показателей. "
                  f"За пределами прогона осталось {prediction['right_censored_points']} точек. "
                  f"Внутри прогона без измерения для сравнения — {prediction['missing_points']}.", "",
                  "Код эпизода читается как `OBS-шаг-номер`. Например, `OBS-8-1` — первый новый эпизод "
                  "на шаге 8. Тот же код указан в плане оператора и в JSON.", "",
                  "| Эпизод | Сигнал, шаг / с | Выпуск, шаг / с | Цель | Гипотеза MITRE | Горизонт, с | Загрузка цели в конце, % (прогноз / факт) | Потери в сети в конце, прогноз / факт |",
                  "|---|---|---|---|---|---:|---|---|"]
        for record in prediction["records"]:
            points = record["horizons"]
            last = max(points, key=lambda p: p["horizon_seconds"]) if points else {}
            loss = "OBS.legitimate_loss_ratio"
            hypotheses = set()
            for classification in (record.get("interpretation") or {}).get("classifications", []):
                label = ATTACK_KIND_DISPLAY_NAMES.get(classification.get("kind"), "")
                technique = classification.get("technique_id")
                if label or technique:
                    hypotheses.add(" · ".join(filter(None, (label, technique))))
            load_prediction = last.get("metrics", {}).get(TARGET_LOAD)
            load_observed = last.get("observed_metrics", {}).get(TARGET_LOAD)
            hypothesis = ", ".join(sorted(hypotheses)) or "не определена"
            if record.get("ambiguous_observation"):
                hypothesis += " (сигналы неоднозначны)"
            lines.append(f"| {record.get('incident_id') or '—'} "
                         f"| {record['detected_step']} / {_display(record['detected_time_seconds'])} "
                         f"| {record['issued_step']} / {_display(record['issued_time_seconds'])} "
                         f"| {', '.join(record['target_ids'] or []) or 'нет данных'} "
                         f"| {hypothesis} | {_display(last.get('horizon_seconds'))} "
                         f"| {_display(load_prediction)} / {_display(load_observed)} "
                         f"| {_display(last.get('metrics', {}).get(loss), percent=True)} / "
                         f"{_display(last.get('observed_metrics', {}).get(loss), percent=True)} |")
        lines += ["", "<details>", "<summary>Признаки, устойчивость и решение арбитра по инцидентам</summary>", ""]
        for record in prediction["records"]:
            spectrum = record.get("spectrum") or {}
            chain = (record.get("interpretation") or {}).get("kill_chain", [])
            stages = [f"{s.get('level', '?')} · {s['label_ru']} ({s['technique_id']})"
                      for s in chain if s.get("status") == "hypothesis"]
            label = " · ".join(filter(None, (record.get("incident_id"), ", ".join(record.get("target_ids") or []))))
            lines += [f"**Шаг {record['issued_step']} · {label or 'сигнал датчика'}.** Спектральный радиус — {_display(spectrum.get('spectral_radius'))}. "
                      f"Коэффициент Ляпунова V(Kz)/V(z) — {_display(record.get('lyapunov_stability_factor'))}.",
                      "Гипотезы об этапах по наблюдениям — " + (", ".join(stages) if stages else "нет данных") + "."]
            window = record.get("window")
            if window:
                lines += [f"Окно наблюдений — {window['observations']} из {window['requested']}. "
                          f"Исправных пар для совместной динамики нагрузки — {len(window['training_end_steps'])}."]
            lines.extend(format_target_objective(obj) for obj in record.get("target_objectives", ()))
            lines.extend(format_origin(row) for row in (record.get("interpretation") or {}).get("classifications", ())
                         if row.get("origin_hypothesis"))
            game = record.get("game_theory") or {}
            peak = record.get("peak_duration_check")
            if peak:
                lower, upper = peak["observed_samples_range"]
                observed_length = str(lower) if lower == upper else f"{lower}–{upper}"
                lines.append(f"Длительность пика в пределах горизонта из {peak['horizon_samples']} отсчётов. "
                             f"Прогноз — {peak['forecast_samples']}, по измерениям — {observed_length}.")
                node = next(iter(record.get("target_utilization_ids", ())), None)
                workload = record.get("server_load_inputs", {}).get(node, {}).get("workload_peak", {})
                if workload.get("history_weight") and workload["demand_peak_samples"] != peak["forecast_samples"]:
                    lines.append(f"Оценка по росту запросов — {workload['demand_peak_samples']} отсч., "
                                 f"по истории — {workload['history_anchor_samples']} отсч. "
                                 f"Число прошлых серий в расчёте — {workload['history_weight']}.")
            action = game.get("recommended_action")
            if action:
                lines.append(f"{describe_defense_choice(game, action)} "
                             f"Чистых равновесий Нэша — {len(game.get('pure_nash_equilibria', []))}.")
                lines += [describe_defense_cost(game, action), "", format_defense_options(game)]
            steps = record["recommendation"].get("steps_ru", [])
            if steps:
                lines += ["", *(f"- {step}" for step in steps)]
            lines.append("")
        lines += ["</details>", "", "<details>", "<summary>Ошибки по каждому горизонту и показателю</summary>", "",
                  "Средняя абсолютная ошибка (MAE) приведена в единицах показателя. "
                  "Базовый прогноз сохраняет значение на момент выпуска. Для обеих ошибок использованы одни и те же пары. "
                  "Для загрузки цели в процентах абсолютная ошибка выражена в процентных пунктах. "
                  "Максимум сравнивается на том же наборе узлов, что и в момент выдачи. "
                  "Одинаковый прогноз одного показателя для одной и той же цели или сети "
                  "на одном выпуске учитывается в ошибке один раз.", "",
                  "| Горизонт, с | Показатель | Единица показателя | Пар | Пропусков | За концом записи | MAE Купмана | MAE базового прогноза |",
                  "|---:|---|---|---:|---:|---:|---:|---:|"]
        for h, row in sorted(prediction["by_horizon_seconds"].items(), key=lambda item: float(item[0])):
            for name, metric in row["metrics"].items():
                lines.append(f"| {h} | {CONSEQUENCE_METRICS[name][0]} | {metric['unit']} | {metric['count']} "
                             f"| {_display(metric.get('missing_count'))} | {_display(metric.get('right_censored_count'))} "
                             f"| {_display(metric['mae'])} | {_display(metric['persistence_mae'])} |")
        lines += ["", "</details>"]
    if prediction["pending_target_ids_at_end"]:
        targets = ", ".join(prediction["pending_target_ids_at_end"])
        lines += ["", f"На последнем шаге получен новый сигнал для {targets}. Шаг выпуска за пределами прогона."]
    windows = summary.get("service_sla_forecast", {}).get("operator_alert_evaluation", {})
    if windows:
        lines += ["", "**Предупреждения оператору о нарушении SLA по потокам**", "",
                  "| После выпуска | Предупреждено / начал в окнах | Всего начал | Ложных | Не проверено |",
                  "|---|---:|---:|---:|---:|"]
        for seconds, row in sorted(windows.items(), key=lambda item: int(item[0])):
            lines.append(f"| До {seconds} с | {row['hits']} / {_display(row.get('onsets_in_issued_windows'))} "
                         f"| {row['onsets']} | {row['false_alarms']} | {row['censored']} |")
        lines += ["", "На ближайшем шаге проверяется точное время начала. За 20 с засчитывается первое "
                  "нарушение того же критерия у того же потока в пределах окна. "
                  "Погрешность значения ровно через 20 с приведена отдельно в таблице прогноза сети."]
        if summary["service_sla_forecast"].get("operator_rule_version") == 6:
            lines += ["", "Для голоса, видео VLC и DNS модель сверяет давление на сервере "
                      "с измерениями на разных ветвях сети. В JSON поле `by_forecast_source` "
                      "показывает исходы по источникам предупреждений. "
                      "Межуровневый прогноз Купмана обозначен `dependency_koopman`."]
    lines += ["", "<details>", "<summary>Проверка прогноза, обучение и наблюдённые события</summary>", "",
              f"За весь прогон принято исправных переходов — {_display(training['accepted_transitions_total'])}. "
              f"До первого сигнала — {_display(training['accepted_transitions_before_first_detection'])}."]
    flow_forecast = summary.get("service_sla_forecast", {})
    if "by_service" in flow_forecast:
        lines += _service_forecast_text(summary)
    elif flow_forecast.get("methods"):
        lines += ["", f"**Предупреждения о нарушениях SLA по потокам за окно {flow_forecast['maximum_horizon_seconds']} с.**",
                  "", "| Метод | Предупреждено начал / наблюдалось | Ложных тревог | Исход ещё неизвестен |",
                  "|---|---:|---:|---:|"]
        for key, label in (("koopman", "Купман"), ("persistence", "Последнее значение"), ("trend", "Линейный тренд")):
            row = flow_forecast["methods"][key]
            lines.append(f"| {label} | {row['hits']} / {row['onsets']} | {row['false_alarms']} | {row['censored']} |")
    lines += ["", "## События сценария для сверки", ""]
    for event in summary["events"]:
        label = event["attack_label_ru"] or ATTACK_KIND_DISPLAY_NAMES.get(event["kind"], event["kind"])
        lines.append(f"- `{event['attack_id']}` · {label}. "
            f"цель `{event['target_id']}`, шаги {_display(event['first_step'])}–{_display(event['last_step'])}.")
        if event.get("scenario_path"):
            origin = {"external": "внешний узел", "router_local": "сам пограничный маршрутизатор",
                      "subscriber": "внутренний абонент"}[event["scenario_origin"]]
            path = " → ".join(f"`{node}`" for node in event["scenario_path"])
            lines.append(f"  Источник по сценарию — {origin}. Путь воздействия — {path}.")
    if not summary["events"]:
        lines.append("События не наблюдались.")
    lines += ["", "</details>"]
    lines += ["", "## Как читать результат", ""]
    lines += [f"- {text}" for text in summary["interpretation_ru"]]
    lines += ["", "[Журнал шагов](step_log.csv) · [Плейбук для программ (JSON)](detection_rules/soc_playbook.json) · "
              "[Правила наблюдения](detection_rules/manifest.json)", ""]
    if "complete_result" in summary["files"]:
        lines += ["[Расчёты JSON](network_dynamics.json) · [Пояснения решений](algorithm_dialogue.md)", ""]
    if "levels" in summary["files"]:
        lines += ["[Уровни сети](charts/network_levels.png) · [План адресации](charts/ip_address_map.png) · "
                  "[Потоки на карте](charts/service_flow_map.png) · [Панель безопасности](charts/security_dashboard.png)",
                  "", "[Нагрузка линий](charts/link_utilization.png) · [Ресурсы узлов](charts/resource_utilization.png)", ""]
    chart_labels = {
        "sla": "Выполнение SLA по классам", "timeline": "Хронология",
        "capacity": "Наиболее загруженные линии", "koopman": "Прогноз Купмана по целям и Gold",
        "lyapunov": "Ляпунов", "arbitrator": "Арбитр", "native_traffic": "Нормальный трафик сети",
        "attack_traffic": "Трафик атак", "target_sla": "SLA атакованных узлов",
    }
    for key, label in chart_labels.items():
        if key in summary["files"]:
            lines.append(f"- [{label}]({summary['files'][key]})")
    text_path.write_text("\n".join(lines), encoding="utf-8")
    return summary
