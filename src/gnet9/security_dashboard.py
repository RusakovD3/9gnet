"""Данные панели тревог: только сохранённые наблюдения, без новых порогов.

Срочность относится ко всей сети и читается из готовой рекомендации L7.
Цепочки показывают наличие наблюдения, а не доказательство проникновения.
"""

from __future__ import annotations

from bisect import bisect_right
from copy import deepcopy
from operator import itemgetter
from typing import Any

from .source_origin import format_origin
from .attacks import MITRE_TACTICS_BY_TECHNIQUE
from .chart_style import AMBER, BLUE, GREEN, MUTED, PURPLE, RED
from .constants import ATTACK_KIND_DISPLAY_NAMES


ATTACK_COLORS = {
    "dos": RED, "ddos": "#8f2752", "syn_flood": "#944077",
    "dns_flood": PURPLE, "application_flood": "#a44716",
    "brute_force": BLUE, "power_attack": AMBER, "dhcp_flood": GREEN,
}
KIND_LABELS = {
    "dos": "DoS · перегрузка", "ddos": "DDoS · распределённая перегрузка",
    "syn_flood": "SYN · неполные соединения", "dns_flood": "DNS · частые запросы",
    "application_flood": "Приложение · тяжёлые запросы",
    "brute_force": "Вход · неудачные попытки", "power_attack": "Питание · нарушение",
}
LEVEL_LABELS = {
    "critical": "Критический", "high": "Высокий", "warning": "Подготовка",
    "watch": "Проверка", "info": "Наблюдение",
}
LEVEL_COLORS = {
    "critical": RED, "high": "#a44716", "warning": AMBER, "watch": BLUE, "info": MUTED,
}
STAGE_LEVELS = {
    "observe": "info", "confirm_observation": "watch", "prepare": "warning",
    "protect": "high", "emergency": "critical",
}
PHASE_LABELS = {
    "active": "Наблюдаемое воздействие",
    "recovery": "Восстановление после воздействия", "history": "История наблюдений",
}
FLOOD_KINDS = {"dos", "ddos", "syn_flood", "dns_flood", "application_flood"}


def peak_security_step(snapshots: list[dict[str, Any]]) -> int:
    """Выбрать индекс самого срочного снимка для иллюстрации после прогона.

    При равной срочности предпочтителен шаг с событием, затем более ранний.
    """
    if not snapshots:
        raise ValueError("Для выбора шага нужен хотя бы один снимок")
    ranks = {stage: rank for rank, stage in enumerate(STAGE_LEVELS)}
    return max(range(len(snapshots)), key=lambda i: (
        ranks.get(_response_stage(snapshots[i]), -1),
        (snapshots[i]["incident_forecast"].get("status") == "issued"
         if "incident_forecast" in snapshots[i] else bool(snapshots[i].get("attacks", {}).get("events"))), -i,
    ))


def build_security_dashboard(snapshots: list[dict[str, Any]], step_index: int) -> dict[str, Any]:
    """Подготовить тревоги до выбранного индекса включительно.

    ``step_index`` — индекс сохранённого снимка, не номер шага модели.
    Время в полях first/last_seen_seconds измеряется в секундах модели.
    Например, признак в t=2 и воздействие в t=4 дают first_seen_seconds=2.
    Будущие снимки и расписание событий не читаются; входы не изменяются.
    """
    return SecurityTimeline(snapshots).dashboard(step_index)


class SecurityTimeline:
    """Индекс изменений по эпизодам. Новый снимок разбирается один раз при просмотре."""

    def __init__(self, snapshots):
        self.snapshots = snapshots
        self.changes = {}
        self.measurements = {}
        self.previous = []
        self.next_index = 0

    def _append(self, index):
        snapshot = self.snapshots[index]
        now = float(snapshot.get("time_seconds", 0.0))
        self.measurements[snapshot.get("step_index"), now] = index
        if "incident_forecast" in snapshot:
            alarms_on_step = _incident_alarms(snapshot, self.previous)
        else:
            alarms_on_step = _snapshot_alarms(snapshot)
        for alarm in alarms_on_step:
            key = alarm["key"]
            changes = self.changes.setdefault(key, [])
            previous = changes[-1][1] if changes else None
            alarm["first_seen_seconds"] = previous["first_seen_seconds"] if previous else now
            alarm["last_seen_seconds"] = now
            if alarm["phase"] == "history" and previous:
                alarm["last_seen_seconds"] = previous["last_seen_seconds"]
            related = previous or {}
            history = list(related.get("observation_history", []))
            if not history or history[-1]["phase"] != alarm["phase"]:
                history.append({"phase": alarm["phase"], "time_seconds": now})
            alarm["observation_history"] = history
            alarm["mitre_technique_candidates"] = sorted(set(alarm["mitre_technique_candidates"])
                                                        | set(related.get("mitre_technique_candidates", [])))
            techniques = alarm["mitre_technique_ids"] or alarm["mitre_technique_candidates"]
            alarm["mitre_tactic_ids"] = sorted({MITRE_TACTICS_BY_TECHNIQUE[item]
                                               for item in techniques
                                               if item in MITRE_TACTICS_BY_TECHNIQUE})
            alarm["_active_seen"] = bool(
                alarm["phase"] == "active" or previous and previous.get("_active_seen")
            )
            alarm["_impact_seen"] = bool(
                alarm["_impact_lines"] or previous and previous.get("_impact_seen")
            )
            alarm["_delivery_seen"] = bool(
                alarm["_delivery_seen"] or previous and previous.get("_delivery_seen")
            )
            changes.append((index, alarm))
        self.previous = alarms_on_step
        self.next_index = index + 1

    def dashboard(self, index):
        if not 0 <= index < len(self.snapshots):
            raise ValueError("Нужен существующий индекс снимка")
        for i in range(self.next_index, index + 1):
            self._append(i)
        current = self.snapshots[index]
        records, current_keys = {}, set()
        for key, changes in self.changes.items():
            end = bisect_right(changes, index, key=itemgetter(0))
            if not end:
                continue
            last, alarm = changes[end - 1]
            records[key] = alarm
            if last == index:
                current_keys.add(key)
        return _dashboard(current, records, current_keys, self, index)

    def reading(self, index, target, metric, step, time):
        found = self.measurements.get((step, time))
        if found is None or found > index:
            return {}
        rows = self.snapshots[found].get("target_objective_observations", {}).get(target, ())
        return next((row for row in rows if _metric_key(row) == _metric_key(metric)), {})


def _metric_key(row):
    return row.get("metric_id"), row.get("client_node"), row.get("server_node"), row.get("service")


def _telemetry(current, alarm, timeline, index):
    """Один и тот же критерий для сигнала, выпуска и доступных точек прогноза."""
    target = alarm["target_id"]
    step, now = current.get("step_index"), current.get("time_seconds")
    metric = alarm.get("_metric") or {"metric_id": "target_resource_utilization_percent"}
    live = timeline.reading(index, target, metric, step, now)
    forecast = []
    predicted = None
    for point in metric.get("forecast", ()):
        future_step, time = point["target_step"], point["target_time_seconds"]
        due = step is not None and now is not None and future_step <= step and time <= now
        measured = timeline.reading(index, target, metric, future_step, time) if due else {}
        if (future_step, time) == (step, now):
            predicted = point["predicted_value"]
        forecast.append({"target_step": future_step, "target_time_seconds": time, "due": due,
                         "predicted_value": point["predicted_value"], "observed_value": measured.get("observed_value")})
    detected = timeline.reading(index, target, metric, alarm.get("detected_step"), alarm["first_seen_seconds"])
    return {"step_index": step, "time_seconds": now, "metric_id": metric["metric_id"],
            "label_ru": metric.get("label_ru", "Загрузка ресурса цели"), "unit": metric.get("unit", "%"),
            "observed_value": live.get("observed_value"), "compliant": live.get("compliant"),
            "threshold": live.get("threshold"), "issue_threshold": metric.get("threshold"),
            "comparison": metric.get("comparison"), "detected_value": detected.get("observed_value"),
            "issued_value": metric.get("observed_value"), "predicted_value": predicted,
            "first_forecast_breach_seconds": metric.get("first_forecast_breach_seconds"), "forecast": forecast}


def _dashboard(current, records, current_keys, timeline, index):
    recommendation = deepcopy(current.get("arbitrator", {}).get("recommendation", {}))
    severity = _severity(current)
    alarms = []
    for key, record in records.items():
        alarm = {**record, "evidence_lines": list(record["evidence_lines"])}
        if "incident_id" in alarm:
            alarm["telemetry"] = _telemetry(current, alarm, timeline, index)
        if key not in current_keys:
            alarm["phase"] = "history"
            alarm["severity"] = "info"
            alarm["evidence_lines"].append(
                "Сигнал больше не наблюдается; устранение причины не подтверждено."
            )
        alarm["phase_label"] = (PHASE_LABELS["history"] if key not in current_keys
                                else alarm.get("phase_label", PHASE_LABELS[alarm["phase"]]))
        alarm["severity_label"] = LEVEL_LABELS[alarm["severity"]]
        alarm["severity_color"] = LEVEL_COLORS[alarm["severity"]]
        alarm["severity_scope"] = "network"
        alarm["chain"] = _local_chain(alarm)
        if "classic_chain" not in alarm:
            alarm["classic_chain"] = _classic_chain(alarm)
        alarms.append(deepcopy({key: value for key, value in alarm.items() if not key.startswith("_")}))
    level_order = list(LEVEL_LABELS)
    alarms.sort(key=lambda alarm: (
        alarm["phase"] == "history", level_order.index(alarm["severity"]),
        alarm["target_id"], alarm["kind"], alarm["key"],
    ))
    return {
        "alarms": alarms,
        "severity_counts": {
            level: sum(alarm["severity"] == level and alarm["phase"] != "history" for alarm in alarms)
            for level in LEVEL_LABELS
        },
        "history_count": sum(alarm["phase"] == "history" for alarm in alarms),
        "recommendation": recommendation,
        "severity_available": _response_stage(current) in STAGE_LEVELS,
        "severity": severity, "severity_label": LEVEL_LABELS[severity],
        "severity_color": LEVEL_COLORS[severity], "severity_scope": "network",
        "level_labels": dict(LEVEL_LABELS), "level_colors": dict(LEVEL_COLORS),
    }


def _response_stage(snapshot: dict[str, Any]) -> str | None:
    arbitrator = snapshot.get("arbitrator", {})
    stage = arbitrator.get("recommendation", {}).get("response_stage")
    if stage is None:
        stage = arbitrator.get("trigger_card", {}).get("response_stage")
    return stage


def _severity(snapshot: dict[str, Any]) -> str:
    return STAGE_LEVELS.get(_response_stage(snapshot), "info")


def _base_alarm(key, target, kind, phase, severity, sources, routes, evidence, impact):
    return {
        "key": key, "target_id": target, "kind": kind,
        "kind_label": KIND_LABELS.get(kind, ATTACK_KIND_DISPLAY_NAMES.get(kind, "Тип не определён")),
        "color": ATTACK_COLORS.get(kind, MUTED), "severity": severity,
        "phase": phase, "source_ids": sorted(set(map(str, sources))),
        "routes": [list(route) for route in routes if len(route) >= 2],
        "mitre_technique_ids": [],
        "mitre_technique_candidates": [],
        "evidence_lines": evidence, "_impact_lines": impact, "_delivery_seen": False,
    }


def _incident_alarms(snapshot, previous):
    """Панель получает тип и этап только из уже выпущенной интерпретации."""
    incident = snapshot["incident_forecast"]
    status = incident.get("status")
    if status == "monitoring":
        return []
    severity = _severity(snapshot)
    result = []
    if "cases" in incident:
        active = set(incident.get("active_case_ids", ()))
        for case in incident["cases"]:
            for target in case["target_ids"]:
                alarm = _issued_alarm(case, target, severity)
                if case["incident_id"] not in active:
                    alarm.update(phase="history", phase_label="Прогноз после сигнала")
                result.append(alarm)
        for case in incident.get("pending_cases", ()):
            for target in case["target_ids"]:
                alarm = _pending_alarm(f"{case['incident_id']}:{target}", target, severity)
                alarm["incident_id"] = case["incident_id"]
                alarm["detected_step"] = case.get("detected_step", snapshot.get("step_index"))
                alarm["recommendation"] = {}
                result.append(alarm)
        keys = {alarm["key"] for alarm in result}
        result.extend({**alarm, "severity": severity, "phase_label": "Наблюдение продолжается"}
                      for alarm in previous if alarm.get("incident_id") in active and alarm["key"] not in keys)
        # Уточнение техники не заменяет план и прогноз, выпущенные ранее.
        reviews = {(update["incident_id"], row["target_id"]): row
                   for update in incident.get("classification_updates", ())
                   if (update["step_index"], update["time_seconds"]) == (snapshot["step_index"], snapshot["time_seconds"])
                   for row in update["interpretation"]["classifications"]}
        for alarm in result:
            row = reviews.get((alarm["incident_id"], alarm["target_id"]))
            if row and alarm.get("issued_step") is not None:
                alarm["latest_review"] = {"time_seconds": snapshot["time_seconds"], "kind": row["kind"],
                                          "technique_id": row.get("technique_id")}
        return result

    # Старые снимки связывали выпуски только по шагу и цели.
    counts = {}
    for row in incident.get("interpretation", {}).get("classifications", []):
        target = row["target_id"]
        index = counts.get(target, 0)
        counts[target] = index + 1
        key = f"incident:{incident.get('detected_step')}:{target}:{index}"
        result.append(_issued_alarm(incident, target, severity, key=key, readings=[row]))
    for target in incident.get("pending_target_ids", []):
        result.append(_pending_alarm(f"incident:{snapshot['step_index']}:{target}:0", target, severity))
    current_targets = {str(item["sensor_node_id"]) for item in snapshot.get("attacks", {}).get("signature_observations", [])
                       if item.get("sensor_node_id") and item.get("signals")}
    if status == "active":
        current_targets.update(incident.get("target_ids", []))
    keys = {alarm["key"] for alarm in result}
    for alarm in previous:
        if alarm["target_id"] in current_targets and alarm["key"] not in keys:
            result.append({**alarm, "severity": severity, "phase_label": "Наблюдение продолжается"})
    return result


def _pending_alarm(key, target, severity):
    alarm = _base_alarm(key, target, "unknown_degradation_or_attack", "active", severity,
                        [], [], ["Датчик зарегистрировал отклонение."], [])
    alarm["phase_label"] = "Сигнал обнаружен"
    alarm["kind_label"] = "Ожидается повторное наблюдение"
    return alarm


def _issued_alarm(case, target, severity, *, key=None, readings=None):
    interpretation = case.get("interpretation", {})
    if readings is None:
        readings = [row for row in interpretation.get("classifications", []) if row["target_id"] == target]
    alarm = _pending_alarm(key or f"{case['incident_id']}:{target}", target, severity)
    kinds = {row["kind"] for row in readings}
    if len(kinds) == 1:
        kind, = kinds
        alarm.update(kind=kind, kind_label=KIND_LABELS.get(kind, ATTACK_KIND_DISPLAY_NAMES.get(kind, kind)),
                     color=ATTACK_COLORS.get(kind, MUTED))
    alarm["phase_label"] = "Прогноз последствий"
    evidence = []
    if "incident_id" in case:
        rec = case.get("recommendation", {})
        game = case.get("game_theory", {})
        action = rec.get("action") or game.get("recommended_action")
        cost = game.get("economics", {}).get("costs_by_action", {}).get(action, {})
        alarm.update(incident_id=case["incident_id"], recommendation=rec, cost=cost,
                     detected_step=case.get("detected_step"), issued_step=case.get("issued_step"),
                     issued_time_seconds=case.get("issued_time_seconds"))
        for obj in case.get("target_objectives", ()):
            if obj["target_id"] != target:
                continue
            alarm["level"] = obj.get("level")
            rows = obj.get("criteria", ())
            # На узлах показываем ресурс цели. Для абонента сначала берём
            # нарушенное требование, затем первое ожидаемое нарушение.
            alarm["_metric"] = min(rows, key=lambda r: (
                r["metric_id"] != "target_resource_utilization_percent",
                r.get("compliant") is not False,
                r.get("first_forecast_breach_seconds") if r.get("first_forecast_breach_seconds") is not None else float("inf"),
                r.get("observed_value") is None), default=None)
            deps = obj.get("dependencies", [])
            if deps:
                alarm["dependent_flow_count"] = sum(d["flow_count"] for d in deps)
                alarm["dependent_gold_count"] = sum(d["flow_count"] for d in deps if d["grade"] == "gold")
            for row in rows:
                value = row.get("observed_value")
                if value is not None:
                    evidence.append(f"При выпуске · {row['label_ru']} — {metric_value(value, row['unit'])}")
    if case.get("ambiguous_observation"):
        evidence.append("Несколько показаний одного канала. Связь с отдельным воздействием неоднозначна.")
    for row in readings:
        if row.get("level"):
            alarm["level"] = row["level"]
        evidence.append(f"Датчик {target} · {row.get('level') or 'уровень неизвестен'}")
        origin = row.get("origin_hypothesis")
        if origin:
            evidence.append(format_origin(row))
            for path in origin.get("observed_paths", [origin["observed_path"]]):
                if len(path) < 2 or path[-1] != target or path in alarm["routes"]:
                    continue
                alarm["routes"].append(list(path))
                alarm["source_confirmed"] = False
                if origin.get("origin") != "unknown" and path[0] not in alarm["source_ids"]:
                    alarm["source_ids"].append(path[0])
            for port in (*origin.get("ports", ()), *origin.get("subscriber_ports", ())):
                evidence.append(f"{port['from']} → {port['to']} · пак/с · эталон {port['t0_pps']:g} · "
                                f"сигнал {port['alarm_pps']:g} · выпуск {port['issue_pps']:g}")
        queue = row.get("queue_evidence", {})
        if "mean_queue_packets" in queue:
            evidence.append(f"Средняя очередь Геленбе {queue['mean_queue_packets']:.3g} пак.")
        technique = row.get("technique_id")
        if technique:
            evidence.append(f"Гипотеза {technique}, модельная вероятность {row['technique_probabilities'][technique]:.0%}.")
    alarm["evidence_lines"] = list(dict.fromkeys(evidence)) or alarm["evidence_lines"]
    alarm["mitre_technique_candidates"] = sorted({t for row in readings for t in row["mitre_technique_candidates"]})
    techniques = {row.get("technique_id") for row in readings}
    alarm["classic_chain"] = [
        {"key": stage["stage"], "label": stage["label_ru"], "status": stage["status"], "level": stage.get("level")}
        for stage in interpretation.get("kill_chain", ()) if stage.get("target_id", target) == target
        and (stage["status"] == "unknown" or stage.get("technique_id") in techniques)
    ]
    return alarm


def metric_value(value, unit):
    if value is None:
        return "Нет замера"
    if isinstance(value, bool):
        return "да" if value else "нет"
    suffix = {"ratio": "доля", "ms": "мс", "kbit/s": "кбит/с", "s": "с",
              "errors/s": "ош./с", "processes": "процессов", "bool": ""}.get(unit, unit)
    return f"{value:.4g}".replace(".", ",") + (suffix if suffix == "%" else f" {suffix}".rstrip())


def _snapshot_alarms(snapshot):
    attacks = snapshot.get("attacks", {})
    koopman = snapshot.get("koopman", {})
    severity = _severity(snapshot)
    observations = attacks.get("target_observations", [])
    matches = {(item.get("target_id"), item.get("kind")): item
               for item in koopman.get("signature_entity_records", [])}
    result = []
    for index, event in enumerate(attacks.get("events", [])):
        target = str(event.get("target_id", ""))
        if not target:
            continue
        kind = str(event.get("kind", "unknown_degradation_or_attack"))
        event_id = str(event.get("attack_id") or kind)
        phase = "recovery" if event.get("is_recovery_effect") else "active"
        observation = observations[index] if index < len(observations) else {}
        if observation.get("target_id") != target:
            observation = {}
        evidence, impact = _event_evidence(event, observation)
        numeric_record = matches.get((target, kind), {})
        match = numeric_record.get("feature_match")
        if match:
            evidence.append(f"Совпадение с числовой строкой стенда: {match['margin_ratio']:g} от порога.")
        sources = event.get("ingress_nodes", [])
        if event.get("scenario_origin") == "external":
            peer = event.get("scenario_source_id")
            if sources:
                evidence.append("Вход в сеть оператора через " + ", ".join(sources))
            sources = [peer] if peer else []
        elif kind == "ddos" and event.get("external_response_ingress_nodes"):
            # У отражения инициаторы запросов и входящие ответы — разные
            # участки. Цветной путь routes показывает именно ответы к цели.
            sources = event["external_response_ingress_nodes"]
        elif kind == "ddos" and event.get("external_segment_modeled") is False:
            sources = [route[0] for route in event.get("routes", []) if route]
        alarm = _base_alarm(
            f"event:{event_id}:{target}", target, kind, phase, severity,
            sources,
            event.get("routes", []) if kind in FLOOD_KINDS and phase == "active" else [],
            evidence, impact,
        )
        if event.get("attack_label_ru"):
            alarm["kind_label"] = event["attack_label_ru"]
        alarm["_delivery_seen"] = bool(
            phase == "active" and kind in FLOOD_KINDS and alarm["routes"] and
            (float(event.get("effective_packet_rate_pps", 0)) > 0 or
             float(event.get("effective_offered_rate_mbps", 0)) > 0)
        )
        if event.get("mitre_technique_id"):
            alarm["mitre_technique_ids"] = [event["mitre_technique_id"]]
        alarm["mitre_technique_candidates"] = numeric_record.get("mitre_technique_candidates", [])
        result.append(alarm)
    return result


def _event_evidence(event, observation):
    evidence, impact = [], []
    signals = event.get("sensor_signals", {})
    for field, label, units in (
        ("dhcp_service_pressure_ratio", "Нагрузка службы DHCP", "доля"),
        ("invalid_prefix_origin_count", "Несоответствия происхождения префикса", "событ."),
        ("unexpected_privilege_transition_count", "Неожиданные переходы привилегий", "событ."),
        ("distinct_probed_services_count", "Разные службы в журнале обращений", "служб"),
        ("user_launched_process_count", "Запуски по действию пользователя", "событ."),
        ("endpoint_cpu_rise_ratio", "Рост загрузки CPU", "доля"),
        ("unusual_egress_bytes_per_second", "Аномальная исходящая передача", "байт/с"),
        ("mobile_link_failure_ratio", "Сбой доступности мобильной линии", "доля"),
    ):
        if field in signals:
            evidence.append(f"{label}: {signals[field]:g} {units}")
    if event.get("kind") == "ddos" and event.get("external_response_ingress_nodes"):
        evidence.append("Вход отражённых ответов: " + ", ".join(event["external_response_ingress_nodes"]))
        evidence.append("Инициаторы исходящих запросов: " + (", ".join(event.get("ingress_nodes", [])) or "не сохранены"))
        if event.get("external_segment_modeled") is False:
            evidence.append("Внешний участок отражения не моделируется; первоисточник не подтверждён.")
    packet_attack = event.get("kind") in FLOOD_KINDS
    if packet_attack and "effective_offered_rate_mbps" in event:
        evidence.append(f"Входящий поток: {float(event['effective_offered_rate_mbps']):g} Мбит/с")
    if packet_attack and "effective_packet_rate_pps" in event:
        evidence.append(f"Атакующие поступления: {float(event['effective_packet_rate_pps']):g} пак./с")
    if "effective_failed_authentication_attempt_count" in event:
        evidence.append(f"Неудачные входы за шаг: {float(event['effective_failed_authentication_attempt_count']):g}")
        evidence.append("Успешный вход этими данными не подтверждён.")
    runtime = event.get("power_runtime", {})
    voltage = observation.get("ups_input_voltage_ratio", runtime.get("input_voltage_ratio"))
    if event.get("kind") == "power_attack" and voltage is not None:
        evidence.append(f"Входное напряжение ИБП: {100 * float(voltage):g}% от номинала")
        evidence.append("Просадка входа сама по себе не означает отключение услуги.")
    availability = observation.get("service_availability_ratio", runtime.get("service_availability_ratio"))
    if availability is not None:
        line = f"Расчётная доступность услуги на цели: {100 * float(availability):g}%"
        evidence.append(line)
        if float(availability) < 1.0:
            impact.append(line)
    if event.get("is_recovery_effect"):
        evidence.append("Сохранено остаточное воздействие во время загрузки и проверки готовности.")
    if not evidence:
        evidence.append("Событие наблюдается; отдельные показатели не сохранены.")
    return evidence, impact


def _local_chain(alarm):
    historical = alarm["phase"] == "history"
    active = alarm["_active_seen"]
    impact = alarm["_impact_seen"]
    return [
        {"key": "detection", "label": "Обнаружение", "status": "observed",
         "detail": "Зарегистрировано наблюдение"},
        {"key": "active", "label": "Воздействие", "status": (
            "current" if alarm["phase"] == "active" else "observed" if active else "unknown"
        ), "detail": "Сохранено наблюдаемое событие" if active else "Не подтверждено"},
        {"key": "impact", "label": "Последствия", "status": (
            "current" if alarm["_impact_lines"] and not historical else "observed" if impact else "unknown"
        ), "detail": "Есть расчёт снижения доступности цели" if impact else "Отдельный ущерб не подтверждён"},
        {"key": "verification", "label": "Проверка", "status": "unknown",
         "detail": ("Восстановление наблюдается; устранение требует проверки"
                    if alarm["phase"] == "recovery" else "Устранение требует подтверждения человеком")},
    ]


def _classic_chain(alarm):
    delivery = alarm["_delivery_seen"]
    objective = alarm["_impact_seen"] and alarm["kind"] != "brute_force"
    stages = [
        ("reconnaissance", "Разведка", False, "Намерение проверочных обращений не установлено"),
        ("weaponization", "Подготовка", False, "Данных о подготовке средств атаки нет"),
        ("delivery", "Доставка", delivery, "Наблюдаются пакеты по сохранённому маршруту" if delivery else "Доставка средств атаки не установлена"),
        ("exploitation", "Эксплуатация", False, "Эксплуатация уязвимости не подтверждена"),
        ("installation", "Закрепление", False, "Установка вредоносного средства не наблюдалась"),
        ("command_control", "Управление", False, "Канал управления злоумышленника не установлен"),
        ("objective", "Цель", objective, "Зафиксирована расчётная потеря доступности цели" if objective else "Достижение цели злоумышленника не установлено"),
    ]
    return [{"key": key, "label": label, "status": "observed" if seen else "unknown", "detail": detail}
            for key, label, seen, detail in stages]
