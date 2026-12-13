"""Показатели конкретного узла, его потоков и проверка выпущенных прогнозов."""

from collections import defaultdict
from math import isfinite

from .incident_analysis import observed_node_metrics, observed_target_loads


# Операторские бюджеты стенда за один интервал. Загрузка 85% оставляет
# 15% резерва. 10 мс — бюджет пребывания пакета в очереди одного узла.
NODE_BUDGETS = (
    ("target_resource_utilization_percent", "Максимальная оценка загрузки ресурса цели", "%", 85., "target_observations"),
    ("cpu_load_percent", "Загрузка ЦП по модели очереди и эталону", "%", 85., "network_state"),
    ("utilization_ratio", "Занятость очереди", "ratio", .85, "network_state"),
    ("mean_delay_ms", "Среднее время пакета в узле", "ms", 10., "network_state"),
)
# Попков Г. В., «ДР», 19.10.2025, гл. 4, MediaStreamingSLIDefinitions:
# irate использует два последних значения счётчика в пределах окна [5m].
MEDIA_SERVER_BUDGETS = (
    ("node_load5", "Средняя нагрузка ЦП и ввода-вывода за 5 минут", "processes", 8.),
    ("tcp_in_errors_irate_5m", "Входные ошибки TCP, irate за 5 минут", "errors/s", 50.),
    ("udp_in_errors_irate_5m", "Входные ошибки UDP, irate за 5 минут", "errors/s", 50.),
    ("tcp_in_errors_plus_timeouts_irate_5m", "Ошибки TCP и тайм-ауты сигнализации, сумма irate", "errors/s", 20.),
)


def failure_distance(runtime, loads, devices):
    """Расстояние до нарушения хотя бы одного бюджета узла.

    Норма по координатам x_i / b_i, b_i > 0. Для объединения полупространств
    x_i > b_i инфимум равен max(0, min(1 - x_i / b_i)). Например, 8 мс
    при бюджете 10 мс дают 0,2. На самой границе бюджет ещё соблюдается.
    """
    readings = observed_node_metrics(runtime, devices)
    nearest = {"distance": None, "compliant": None}
    count = 0
    for node in sorted(devices):
        for key, _, unit, limit, source in NODE_BUDGETS:
            value = loads.get(node) if source == "target_observations" else readings.get(node, {}).get(key)
            if type(value) not in (int, float) or not isfinite(value) or value < 0:
                continue
            count += 1
            gap = (limit - value) / limit
            if gap < nearest.get("signed_margin", float("inf")):
                nearest = {"node_id": node, "metric_id": key, "unit": unit, "value": value,
                           "limit": limit, "signed_margin": gap, "distance": max(0., gap),
                           "compliant": _passes(value, limit, "lte")}
    return {**nearest, "observed_count": count, "device_count": len(devices)}


def _passes(value, threshold, comparison):
    if value is None or threshold is None:
        return None
    if comparison == "lt":
        return value < threshold
    if comparison == "lte":
        return value <= threshold + 1e-12
    if comparison == "gte":
        return value + 1e-12 >= threshold
    return value == threshold if comparison == "eq" else None


def _criterion(key, label, unit, value, threshold, comparison, source, origin, **extra):
    return {"metric_id": key, "label_ru": label, "unit": unit, "observed_value": value,
            "threshold": threshold, "policy_threshold": threshold, "comparison": comparison,
            "compliant": _passes(value, threshold, comparison), "threshold_source": source,
            "value_origin": origin, **extra}


def _node_criteria(target, values, loads, runtime, now):
    result = []
    for key, label, unit, threshold, origin in NODE_BUDGETS:
        value = loads.get(target) if origin == "target_observations" else values.get(key)
        result.append(_criterion(key, label, unit, value, threshold, "lte", "GNet9_model_step_budget", origin))
    if target == "SRV_MEDIA":
        samples = runtime.get("service_indicator_observations", ())
        for key, label, unit, limit in MEDIA_SERVER_BUDGETS:
            matched = {s["value"] for s in samples if s.get("node_id") == target and s.get("metric_id") == key
                       and s.get("window_seconds") == 300 and s.get("unit") == unit and s.get("time_seconds") == now
                       and type(s.get("value")) in (float, int) and isfinite(s["value"]) and s["value"] >= 0}
            value = next(iter(matched)) if len(matched) == 1 else None
            result.append(_criterion(key, label, unit, value, limit if value is not None else None, "lt",
                                     "Popkov_MediaStreamingSLA" if value is not None else "unavailable",
                                     "service_indicator_observations", window_seconds=300))
    return result


def _flow_criteria(flow, policy):
    metrics = flow.get("slo_evaluation", {}).get("metrics", {})
    source = "policies/l1_policies.d0sl#" + policy.get("name", "")
    common = {"flow_id": flow.get("flow_id"), "service": flow["traffic_kind"], "grade": flow.get("sla_grade"),
              "client_node": flow["client_node"], "server_node": flow.get("server_node")}
    rows = []
    for key, m in metrics.items():
        required = m.get("required", True)
        row = _criterion(key, m.get("label_ru", key), m["unit"], m.get("observed_value"),
                         m.get("effective_budget_value", m.get("budget_value")), m["comparison"], source,
                         m.get("value_origin"), policy_threshold=m.get("budget_value"), required=required,
                         evidence=m.get("evidence"), **common)
        row["compliant"] = m.get("compliant") if required else None
        rows.append(row)

    # Некоторые услуги оцениваются по своей прикладной метрике (например,
    # FTP — по времени завершения и повторным передачам). Показываем также
    # транспортные измерения, для которых абонентская политика задала бюджет.
    keys = set(metrics)
    count, drops = flow.get("packet_count"), flow.get("observed_dropped_packets")
    loss = None if not count or drops is None else 100 * drops / count
    interval, payload = flow.get("interval_seconds"), flow.get("payload_bytes")
    offered = payload * 8 / (1000 * interval) if interval and payload is not None else None
    delivered = offered * (1 - loss / 100) if offered is not None and loss is not None else None
    queue = flow.get("transport_queue", {})
    if flow.get("transport") == "TCP" and queue.get("goodput_mbps") is not None:
        delivered = queue["goodput_mbps"] * 1000
    extras = (
        ({"network_packet_loss_percent", "conference_media_loss_percent", "ll_hls_transport_loss_percent",
          "generic_packet_loss_percent"}, "transport_packet_loss_percent", "Потери пакетов", "%", loss,
         "packet_loss_budget_percent", "aggregate_flow_packet_counters"),
        ({"one_way_media_latency_ms", "conference_video_latency_ms", "dns_response_rtt_ms",
          "ll_hls_live_edge_latency_ms", "generic_one_way_latency_ms"}, "transport_delay_ms", "Задержка пути", "ms",
         flow.get("one_way_latency_ms"), "latency_budget_ms", "current_routed_path"),
        ({"jitter_ms", "conference_jitter_ms"}, "transport_jitter_ms", "Джиттер", "ms",
         queue.get("jitter_ms"), "jitter_budget_ms", "finite_gelenbe_delay_variance"),
        ({"media_bitrate_kbps", "ftp_goodput_kbps", "ll_hls_delivered_bitrate_kbps"},
         "transport_delivered_bitrate_kbps", "Доставленный битрейт", "kbit/s", delivered,
         "min_bitrate_kbps", "payload_delivery_on_current_flow"),
    )
    for represented, key, label, unit, value, field, origin in extras:
        if represented & keys or field not in policy:
            continue
        limit = policy[field]
        if unit == "kbit/s" and flow.get("arrival_process") == "poisson" and offered is not None:
            limit = min(limit, offered)
        row = _criterion(key, label, unit, value, limit, "gte" if unit == "kbit/s" else "lte",
                         source, origin, policy_threshold=policy[field], required=bool(count),
                         scope="supplemental_transport_indicator", **common)
        if not count:
            row["compliant"] = None
        rows.append(row)
    return rows


def _dependencies(flows, predictions_by_stream, now, forecast_times):
    """Связать ущерб с конкретным потоком на фиксированном маршруте и моментом."""
    groups = {}
    for flow in flows:
        service, grade = flow["traffic_kind"], flow.get("sla_grade")
        group = groups.setdefault((service, grade), {"service": service, "grade": grade, "flow_count": 0,
                                  "failed_flow_count": 0, "assessed_flow_count": 0, "routes": [], "at_risk_flows": []})
        group["flow_count"] += 1
        slo = flow.get("slo_evaluation", {})
        passed = slo.get("compliant")
        risks = defaultdict(set)
        if passed is not None and slo.get("assessment_state") != "not_assessable":
            group["assessed_flow_count"] += 1
            group["failed_flow_count"] += int(not passed)
            if not passed:
                risks[0].update(slo.get("failed_metric_ids", ()))
        client, server = flow.get("client_node"), flow.get("server_node")
        for w in predictions_by_stream.get((client, service), ()):
            time = w["target_time_seconds"]
            if (time not in forecast_times or time <= now or w.get("grade") not in (None, grade)
                    or w.get("server_node") not in (None, server)):
                continue
            if "compliant" in w:
                failed = w["compliant"] is False
            elif "predicted_headroom" in w:
                failed = w["predicted_headroom"] < 0
            else:
                passed = _passes(w.get("predicted_value"), w.get("predicted_budget"), w.get("comparison"))
                failed = passed is False
            if failed:
                risks[time-now].add(w["criterion"])
        route = flow.get("route")
        for horizon, criteria in sorted(risks.items()):
            group["at_risk_flows"].append({"route": list(route or ()), "client_node": client, "server_node": server,
                                           "horizon_seconds": horizon, "criteria": sorted(criteria)})
        if route and route not in group["routes"]:
            group["routes"].append(list(route))
    return list(groups.values())


def _key(row):
    # flow_id включает номер шага. Поток связывают фиксированные концы и услуга.
    return row.get("client_node"), row.get("server_node"), row.get("service"), row["metric_id"]


def _forecast(row, case, previous, warnings):
    """Поточечный прогноз из данных на выпуске, в единицах критерия.

    Для загрузки ЦП и очереди с двумя соседними наблюдениями сохраняем
    последний прирост на один шаг, далее каждый прирост вдвое меньше.
    Например, рост 30→40% даёт 50%, затем 55%. Это локальное допущение.
    """
    now, key = row["observed_value"], row["metric_id"]
    result = []
    breach = None
    for i, p in enumerate(case.get("horizons", ()), start=1):
        time, limit = p["target_time_seconds"], row["threshold"]
        value, source = now, "last_observed_value"
        warning = warnings.get((row.get("client_node"), row.get("service"), key, time))
        if now is None or row["compliant"] is None:
            value, source = None, "unavailable"
        elif warning:
            value, source = warning["predicted_value"], warning["forecast_source"]
            limit = warning.get("predicted_budget", limit)
        elif key == "target_resource_utilization_percent":
            value = (p.get("metrics", {}).get("OBS.maximum_target_utilization_percent")
                     if case.get("target_utilization_ids") == case.get("target_ids") and len(case["target_ids"]) == 1
                     else None)
            source = "incident_koopman_target_projection" if value is not None else "unavailable"
        elif previous is not None and key in {"cpu_load_percent", "utilization_ratio", "mean_delay_ms"}:
            value = max(0., now + (now - previous) * (2 - .5 ** (i - 1)))
            if row["unit"] in {"%", "ratio"}:
                value = min(value, 100. if row["unit"] == "%" else 1.)
            source = "halving_last_node_increment"
        passed = (warning["compliant"] if warning and value is not None and "compliant" in warning
                  else _passes(value, limit, row["comparison"]))
        details = ({k: warning[k] for k in ("training_pairs_used", "coefficient_used", "nominal_offered_kbps",
                    "delivery_efficiency", "route_drift_ms_per_step", "observed_route_flows") if k in warning}
                   if warning else {})
        if passed is False and breach is None:
            breach = time
        result.append({"target_step": p["target_step"], "target_time_seconds": time,
                       "predicted_value": value, "threshold": limit, "compliant": passed, "forecast_source": source, **details})
    return {**row, "first_forecast_breach_seconds": breach,
            "seconds_until_forecast_breach": breach - case["issued_time_seconds"] if breach is not None else None,
            "forecast": result}


class TargetObjectiveMonitor:
    """Сохраняет измерения обнаруженной цели от обнаружения до конца прогноза."""

    def __init__(self):
        self.until = {}
        self.previous_step = None
        self.previous = {}

    def observe(self, model, snapshot, incident, warnings):
        step, now = snapshot["step_index"], snapshot["time_seconds"]
        self.until = {k: v for k, v in self.until.items() if v >= step}
        cases = incident.get("cases", ())
        for case in cases:
            last = max((p["target_step"] for p in case.get("horizons", ())), default=step)
            for target in case["target_ids"]:
                self.until[target] = max(last, self.until.get(target, step))
        targets = set(self.until) | set(incident.get("pending_target_ids", ()))
        if not targets:
            self.previous = {}
            self.previous_step = step
            return
        traffic = snapshot.get("traffic", {})
        runtime = traffic.get("network_state", {})
        nodes = observed_node_metrics(runtime, targets)
        loads = observed_target_loads(snapshot.get("attacks", {})) or {}
        flows = defaultdict(list)
        for flow in traffic.get("flows", ()):
            if flow.get("is_attack_traffic") or flow.get("security_excluded_from_sla_accounting"):
                continue
            path = set(flow.get("route", ())) | {flow.get("client_node"), flow.get("server_node"), flow.get("service_node")}
            for target in targets & path:
                flows[target].append(flow)
        readings = {}
        for target in sorted(targets):
            attrs = model.graph.nodes[target] if target in model.graph else {}
            if attrs.get("level") == "L1":
                rows = [r for f in flows[target] if f.get("client_node") == target
                        for r in _flow_criteria(f, attrs.get("d0sl_policy", {}))]
            else:
                rows = _node_criteria(target, nodes.get(target, {}), loads, runtime, now)
            readings[target] = rows
        snapshot["target_objective_observations"] = {
            target: [{k: row.get(k) for k in ("metric_id", "client_node", "server_node", "service",
                      "observed_value", "threshold", "compliant")} for row in rows] for target, rows in readings.items()}
        warning_index = {(w["flow_id"], w["service"], w["criterion"], w["target_time_seconds"]): w for w in warnings}
        predictions_by_stream = defaultdict(list)
        for w in warning_index.values():
            predictions_by_stream[w["flow_id"], w["service"]].append(w)
        previous = self.previous if self.previous_step == step - 1 else {}
        aggregate = {}
        for case in cases:
            objectives = []
            forecast_times = {p["target_time_seconds"] for p in case.get("horizons", ())}
            for target in case["target_ids"]:
                attrs = model.graph.nodes[target] if target in model.graph else {}
                criteria = [_forecast(row, case, previous.get((target, _key(row))), warning_index)
                            for row in readings[target]]
                times = [r["first_forecast_breach_seconds"] for r in criteria if r["first_forecast_breach_seconds"] is not None]
                objective = {"target_id": target, "role": attrs.get("role"), "level": attrs.get("level"),
                             "observation_cutoff_seconds": now, "criteria": criteria,
                             "first_forecast_breach_seconds": min(times, default=None),
                             "dependencies": _dependencies(flows[target], predictions_by_stream, now, forecast_times),
                             "measurement_scope": "current_simulation_step"}
                if attrs.get("level") == "L1":
                    objective["policy_windows"] = list(attrs.get("d0sl_policy", {}).get("slo", ()))
                objectives.append(objective)
                aggregate.setdefault(target, objective)
            case["target_objectives"] = objectives
        if cases:
            incident["target_objectives"] = list(aggregate.values())
        self.previous = {(target, _key(row)): row["observed_value"] for target, rows in readings.items() for row in rows}
        self.previous_step = step


def compare_target_objectives(objectives, snapshots_by_step_time):
    """Присоединить измерение в точной точке (шаг, время) без изменения выпуска."""
    result = []
    for obj in objectives:
        criteria = []
        for row in obj["criteria"]:
            points = []
            for p in row["forecast"]:
                key = p["target_step"], p["target_time_seconds"]
                snap = snapshots_by_step_time.get(key, {})
                actual = {}
                if (snap.get("step_index"), snap.get("time_seconds")) == key:
                    candidates = snap.get("target_objective_observations", {}).get(obj["target_id"], ())
                    actual = next((r for r in candidates if _key(r) == _key(row)), {})
                points.append({**p, "observed_value": actual.get("observed_value"),
                               "observed_threshold": actual.get("threshold"), "observed_compliant": actual.get("compliant")})
            criteria.append({**row, "forecast": points})
        result.append({**obj, "criteria": criteria})
    return result


def format_target_objective(obj):
    """Короткая строка по цели для плейбука и отчёта."""
    def value(x):
        if isinstance(x, bool):
            return "да" if x else "нет"
        return f"{x:.4g}" if x is not None else "нет данных"

    rows = []
    unmeasured = []
    ordered = sorted(obj["criteria"], key=lambda r: (r["compliant"] is not False,
                     r["first_forecast_breach_seconds"] is None, r["compliant"] is None))
    for row in ordered:
        if row["compliant"] is None and row["observed_value"] is None:
            unmeasured.append(row["label_ru"])
            continue
        op = {"lte": "≤", "gte": "≥", "lt": "<", "eq": "="}.get(row["comparison"], "")
        unit = {"ratio": "доля", "processes": "процессов", "errors/s": "ош./с", "ms": "мс",
                "kbit/s": "кбит/с", "bool": "", "s": "с"}.get(row["unit"], row["unit"])
        item = f"{row['label_ru']} {value(row['observed_value'])} {unit}".strip()
        if row["threshold"] is not None:
            item += f" (порог {op} {value(row['threshold'])})"
        status = {True: "в пределах", False: "нарушен порог", None: "без оценки"}
        item += f", при выпуске {status[row['compliant']]}"
        breach = row["first_forecast_breach_seconds"]
        if breach is not None:
            point = next(p for p in row["forecast"] if p["target_time_seconds"] == breach)
            item += f", в {breach:g} с прогноз {value(point['predicted_value'])} {unit}".rstrip()
            if point["forecast_source"] == "last_observed_value":
                item += " при сохранении текущего значения"
            if "observed_value" in point:
                item += f", последующее измерение {value(point['observed_value'])}"
        rows.append(item)
    if unmeasured:
        rows.append("Без измерений: " + ", ".join(unmeasured))
    dependencies = ", ".join(f"{d['service']} {d['grade']} ({d['flow_count']})" for d in obj["dependencies"])
    summary = ". ".join(rows) if rows else "измерения критериев отсутствуют"
    sources = {r["threshold_source"] for r in obj["criteria"] if r["threshold"] is not None}
    budgets = []
    if any(s.startswith("policies/l1_policies.d0sl") for s in sources):
        budgets.append("абонентская политика d0sl, проверка на шаге")
    if "GNet9_model_step_budget" in sources:
        budgets.append("модельные бюджеты GNet9 на шаге")
    if "Popkov_MediaStreamingSLA" in sources:
        budgets.append("Попков, MediaStreamingSLA, окно 5 мин")
    provenance = ", ".join(budgets) or "нет сопоставимого порога"
    return f"{obj['target_id']} — {summary}. Источник порогов: {provenance}. Зависимые потоки: {dependencies or 'нет данных'}."
