"""Обнаружение по текущей телеметрии и прогноз последствий на следующем отсчёте."""

from collections import defaultdict
from dataclasses import dataclass, field
from statistics import median_low

import numpy as np
from .attack_signatures import POWER_NOMINAL, signature_history_steps
from .constants import CONSEQUENCE_METRICS
from .forecast_window import slow_deficit
from .incident_analysis import (capture_incident_evidence, distinct_sensor_readings, interpret_incident,
                                observation_channel, target_saturation)

def measured_signatures(attack_state):
    """На входе текущие показания датчиков. Сценарная разметка не задаёт детектирование."""
    rows = attack_state.get("signature_observations")
    if "signature_observations" not in attack_state:
        rows = [{"sensor_node_id": row.get("target_id"), "signals": row.get("sensor_signals")}
                for row in attack_state.get("events", ())]
    return [row for row in distinct_sensor_readings(rows or ())
            if any(value != POWER_NOMINAL.get(name, 0.) for name, value in row["signals"].items())]


def geometric_alarm(local, *, degraded, flows=None):
    """Для анонимного сигнала нужны ущерб услуге и отклонение по обеим локальным мерам."""
    if not local or not degraded:
        return []
    affected, links = set(), set()
    for flow in flows or ():
        if flow.get("is_attack_traffic") or flow.get("security_excluded_from_sla_accounting"):
            continue
        if flow.get("slo_evaluation", {}).get("compliant") is not False and not flow.get("observed_dropped_packets"):
            continue
        route = flow.get("route", ())
        affected.update(route)
        affected.update(flow.get(k) for k in ("client_node", "server_node", "service_node"))
        links.update(frozenset(pair) for pair in zip(route, route[1:]))
    targets = set()
    for kind in ("vertices", "edges"):
        block = local[kind]
        entities = block.get("joint_outlier_ids")
        if entities is None:  # Прежние снимки содержали только первые пять объектов.
            limit = local["innovation_chi_square_threshold"]
            if block["hausdorff_mahalanobis_to_t0"] ** 2 <= limit:
                continue
            entities = [row["entity_id"] for row in block["top_deformed_entities"]
                        if row["innovation_chi_square"] > limit]
        for entity in entities:
            if kind == "edges":
                if flows is None or frozenset(entity) in links:
                    targets.update(map(str, entity))
            elif flows is None or entity in affected:
                targets.add(str(entity))
    return sorted(targets)


@dataclass
class IncidentMonitor:
    # Канал -> показания -> эпизоды, которые остаются возможными по наблюдениям.
    active: dict = field(default_factory=dict)
    pending: dict = field(default_factory=dict)
    last_step: int | None = None
    geometric_candidates: set = field(default_factory=set)
    latest: dict = field(default_factory=dict)
    review_history: dict = field(default_factory=dict)

    def observe(self, *, step, time, signatures, geometric_targets, local, runtime_state, model):
        if self.last_step is not None and step <= self.last_step:
            raise ValueError("Шаг наблюдения инцидента должен расти")
        if self.last_step is not None and step != self.last_step + 1:
            self.active.clear()
            self.pending.clear()
            self.review_history.clear()
        self.latest.clear()
        # Без показаний датчика требуем повторения локального отклонения на
        # той же цели. Единичное нарушение остаётся в статистике качества.
        candidates = set(geometric_targets)
        geometric_targets = sorted(candidates & self.geometric_candidates) if self.last_step == step - 1 else []
        self.geometric_candidates = candidates
        self.last_step = step
        previous = self.active
        self.active = {}
        due = self.pending
        self.pending = {}
        evidence = capture_incident_evidence(signatures, runtime_state, model,
                                             target_ids=geometric_targets, step_index=step) if signatures or geometric_targets else []
        channels = defaultdict(dict)
        for row in evidence:
            signals = row["signals"]
            key = observation_channel(row["target_id"], signals)
            channels[key][tuple(sorted(signals.items()))] = row

        sensor_nodes = {str(row["sensor_node_id"]) for row in signatures}
        geometric_nodes = set(geometric_targets)

        def begin(rows, *, ambiguous=False):
            target = rows[0]["target_id"]
            identifier = f"OBS-{step}-{len(self.pending) + 1}"
            self.pending[identifier] = {
                "report": {"incident_id": identifier, "status": "pending", "detected_step": step,
                           "detected_time_seconds": time, "target_ids": [target],
                           "detection": {"signature_sensor_ids": [target] if target in sensor_nodes else [],
                                         "geometric_target_ids": [target] if target in geometric_nodes else []},
                           "ambiguous_observation": ambiguous},
                "evidence": rows, "continued": False,
            }
            return frozenset((identifier,))

        def continue_observation(ids, row):
            if len(ids) == 1:
                identifier, = ids
                self.latest[identifier] = (time, row)
                case = due.get(identifier)
                if case and not case["report"]["ambiguous_observation"]:
                    prior, = case["evidence"]
                    case["evidence"] = [{**row, "previous_signals": prior["signals"],
                                         "previous_queue_evidence": prior["queue_evidence"]}]
                    case["continued"] = True

        for channel, samples in sorted(channels.items()):
            old = previous.get(channel, {})
            current = self.active[channel] = {}
            # Сначала связываем неизменившиеся показания независимо от их порядка.
            for values in old.keys() & samples.keys():
                current[values] = old[values]
                continue_observation(old[values], samples[values])
            remaining = sorted(samples.keys() - old.keys())
            unmatched = sorted(old.keys() - samples.keys())
            if not unmatched:
                for values in remaining:
                    current[values] = begin([samples[values]])
            elif len(unmatched) == len(remaining) == 1:
                values, = remaining
                ids = old[unmatched[0]]
                current[values] = ids
                continue_observation(ids, samples[values])
            elif remaining:
                # Несколько разных отсчётов одного канала одновременно изменились.
                # Известен только прирост их числа. Сохраняем общую гипотезу,
                # пока измерения не позволят различить соответствие.
                possible = frozenset().union(*(old[values] for values in unmatched))
                for identifier in possible.intersection(due):
                    due[identifier]["report"]["ambiguous_observation"] = True
                if len(remaining) > len(unmatched):
                    possible |= begin([samples[v] for v in remaining], ambiguous=True)
                current.update(dict.fromkeys(remaining, possible))

        active_ids = set().union(*(ids for values in self.active.values() for ids in values.values()))
        pending = [dict(case["report"]) for case in self.pending.values()]
        cases = [dict(case["report"], status="issued", issued_step=step, issued_time_seconds=time, horizons=[])
                 for case in due.values()]
        issuing = cases or pending
        targets = sorted({t for case in issuing for t in case["target_ids"]})
        source = (cases or pending or [{}])[0]
        report = {
            "status": "issued" if cases else "pending" if pending else "active" if channels else "monitoring",
            "detected_step": source.get("detected_step"), "detected_time_seconds": source.get("detected_time_seconds"),
            "issued_step": step if cases else None, "issued_time_seconds": time if cases else None,
            "target_ids": targets if issuing else sorted({target for target, _ in channels}),
            "pending_target_ids": sorted({t for case in pending for t in case["target_ids"]}),
            "horizons": [], "detection": None, "cases": cases, "pending_cases": pending,
            "active_case_ids": sorted(active_ids), "geometric_candidates": sorted(candidates),
        }
        if self.pending:
            detection = {
                "signature_sensor_ids": sorted(sensor_nodes.intersection(report["pending_target_ids"])),
                "geometric_target_ids": sorted(geometric_nodes.intersection(report["pending_target_ids"])),
                "hausdorff_mahalanobis_to_t0": max(local[k]["hausdorff_mahalanobis_to_t0"]
                                                   for k in ("vertices", "edges")) if local else None,
                "maximum_innovation_chi_square": max(max(local[k]["innovation_chi_square_by_entity"], default=0.)
                                                     for k in ("vertices", "edges")) if local else None,
            }
            for case in self.pending.values():
                case["detection"] = detection
            report["detection"] = detection
        if not due:
            return report, None
        report["detection"] = next(iter(due.values()))["detection"]
        return report, {"evidence": [row for entry in due.values() for row in entry["evidence"]],
                        "continued": any(entry["continued"] for entry in due.values()), "cases": list(due.values())}

    def reassess(self, report, *, step_seconds):
        """Уточнять гипотезу только при непрерывном однозначном наблюдении после выпуска."""
        updates = report["classification_updates"] = []
        prior = self.review_history
        self.review_history = {}
        limit = signature_history_steps(step_seconds) - 1
        for identifier in sorted(self.latest.keys() & prior.keys()):
            time, row = self.latest[identifier]
            radius, history = prior[identifier]
            interpretation = interpret_incident(
                [{**row, "_history": history}], step_seconds=step_seconds, spectral_radius=radius,
            )
            updates.append({"incident_id": identifier, "step_index": row["step_index"],
                            "time_seconds": time, "interpretation": interpretation})
            self.review_history[identifier] = radius, [row, *history[:limit - 1]]
        for case in report["cases"]:
            identifier = case["incident_id"]
            if identifier not in self.latest or case.get("ambiguous_observation"):
                continue
            row, = case["interpretation"]["classifications"]
            first = {"signals": row["previous_signals"], "queue_evidence": row["previous_queue_evidence"]}
            self.review_history[identifier] = case["spectrum"]["spectral_radius"], [self.latest[identifier][1], first]


def _single_load(bounds):
    return bounds[0] if bounds is not None and bounds[0] == bounds[1] else None


@dataclass
class ServerPeakHistory:
    """Длины наблюдавшихся серий на физическом пределе 100%, в отсчётах одного узла."""
    lengths: list[int] = field(default_factory=list)
    completed_lengths: list[int] = field(default_factory=list)
    current_samples: int = 0

    @property
    def censored_count(self):
        return len(self.lengths) - len(self.completed_lengths)

    def observe(self, bounds, previous_bounds):
        saturated, previous = target_saturation(bounds), target_saturation(previous_bounds)
        if self.current_samples and (previous is not True or saturated is not True):
            self.lengths.append(self.current_samples)
            if previous is True and saturated is False:
                self.completed_lengths.append(self.current_samples)
            self.current_samples = 0
        # Начало серии требует соседнего замера ниже предела. После разрыва
        # повторное появление на 100% может относиться к тому же пику.
        if saturated is True and (self.current_samples or previous is False):
            self.current_samples += 1

    def estimate(self, current_load, projected_load):
        if not self.lengths or projected_load < 100. or (current_load == 100. and not self.current_samples):
            return None
        duration = median_low(self.lengths)
        # У оборванной серии длина ограничена только снизу. Для верхней
        # границы медианы такие серии стоят после всех измеренных окончаний.
        rank = (len(self.lengths) - 1) // 2
        upper = sorted(self.completed_lengths)[rank] if rank < len(self.completed_lengths) else None
        return {"past_peaks": len(self.lengths), "censored_peaks": self.censored_count,
                "median_samples": duration, "median_upper_samples": upper, "already_observed_samples": self.current_samples,
                "forecast_peak_samples": max(0, duration - self.current_samples)}


def _workload_peak(node, evidence, baseline, prior, current, retention, horizon_steps, history):
    """Число будущих отсчётов, на которых расчётный спрос достигает 100% мощности."""
    if not (baseline <= current < 100. and prior < current and 0. < retention < 1.):
        return None
    demand = current + retention * (current - prior)
    if demand < 100.:
        return None
    readings = [row for row in evidence if row["target_id"] == node]
    if len(readings) != 1:
        return None
    row = readings[0]
    previous_pressure = row.get("previous_signals", {}).get("application_work_pressure_ratio", 0.)
    pressure = row["signals"].get("application_work_pressure_ratio", 0.)
    if not 0. < previous_pressure < pressure <= 1.:
        return None

    # Дополнительный спрос в п. п. загрузки за шаг. Его начальная величина
    # воспроизводит первый шаг тренда. При продолжении затухает с коэффициентом K.
    impulse = demand - baseline - retention * (current - baseline)
    samples = 1
    while samples < horizon_steps:
        impulse *= retention
        demand = baseline + retention * (demand - baseline) + impulse
        if demand < 100.:
            break
        samples += 1
    result = {"previous_pressure_ratio": previous_pressure, "current_pressure_ratio": pressure,
              "demand_peak_samples": samples, "forecast_peak_samples": samples}
    if history:
        # История даёт типичную длину прошлого пика. Один завершённый пик
        # и новая оценка имеют равный вес. Обрывы подтверждают только нижнюю границу.
        anchor = max(samples, min(horizon_steps, history["median_samples"]))
        weight = history["past_peaks"]
        upper = history["median_upper_samples"]
        if upper is not None and samples > upper:
            anchor = upper
            weight -= history["censored_peaks"]
        total_weight = weight + 1
        result.update(history_anchor_samples=anchor, history_weight=weight,
                      forecast_peak_samples=(samples + weight * anchor + total_weight // 2) // total_weight)
    return result


def _target_load_projection(report, scope, ranges, previous, reference_cpu, retention, peak_histories,
                            evidence, horizon_steps):
    """Уровень восстановления (%), начальная оценка (%) и срок её удержания (отсчёты)."""
    floor, first, hold = [], [], []
    server_inputs = {}
    for node in scope:
        low, high = ranges[node]
        prior = _single_load(previous.get(node))
        baseline = low
        first_load = low + retention * (high - low)
        hold_samples = 1
        if node in reference_cpu and low == high and prior is not None:
            estimate = float(np.clip(high + retention * (high - prior), 0., 100.))
            history = peak_histories.get(node)
            peak = history.estimate(high, estimate) if history is not None else None
            if prior != high or peak is not None:
                baseline, first_load = reference_cpu[node], estimate
                server_inputs[node] = {"reference_cpu_percent": baseline, "previous_load_percent": prior,
                                       "current_load_percent": high}
                if peak is not None:
                    hold_samples = peak["forecast_peak_samples"]
                    server_inputs[node]["peak_history"] = peak
                workload = _workload_peak(node, evidence, baseline, prior, high, retention, horizon_steps, peak)
                if workload is not None:
                    hold_samples = workload["forecast_peak_samples"]
                    server_inputs[node]["workload_peak"] = workload
        floor.append(baseline)
        first.append(first_load)
        hold.append(hold_samples)
    if server_inputs:
        report["server_load_inputs"] = server_inputs
        peak_count = sum("peak_history" in inputs for inputs in server_inputs.values())
        workload_count = sum("workload_peak" in inputs for inputs in server_inputs.values())
        if workload_count:
            assumption = ("application_pressure_peak_then_t0_recovery" if workload_count == len(scope)
                          else "mixed_node_projections")
        elif peak_count == len(scope):
            assumption = "observed_peak_duration_then_t0_recovery"
        elif not peak_count and len(server_inputs) == len(scope):
            assumption = "server_trend_then_t0_recovery"
        else:
            assumption = "mixed_node_projections"
    elif any(ranges[node][0] != ranges[node][1] for node in scope):
        assumption = "decaying_excess_above_concurrent_minimum"
    else:
        assumption = "last_measured_level"
    report["target_load_assumption"] = assumption
    return np.array(floor), np.array(first), np.array(hold)


def issue_consequences(report, due, *, names, reference, scales, current, previous, operator,
                       energy_matrix, revision, step_seconds, horizon_steps,
                       target_ranges=None, previous_target_ranges=None, server_reference_cpu=None, network_continued=None,
                       unavailable_metrics=(), previously_unavailable_metrics=(), server_peak_histories=None, window=None):
    """На нормированных координатах z[h+1] = K z[h] + u.

    При продолжающемся сигнале последний наблюдённый импульс u = z[n+1] − K z[n]
    действует на первом интервале. Далее сетевые показатели затухают свободно.
    Сервер с эталонной загрузкой и двумя разными однозначными замерами переносит тенденцию
    на один шаг. При достижении 100% история узла задаёт время до начала
    затухания к t0. При росте нагрузки и давления запросов срок пика оценивается
    по затухающему спросу с учётом границ медианы прошлых пиков.
    Например, K=0,85, z[n]=0,2 и z[n+1]=0,3 дают 0,385, затем 0,32725.
    Сценарии показывают постоянное воздействие и свободное затухание. Доли
    и проценты ограничиваются физической областью в исходных единицах.
    """
    target_metric = "OBS.maximum_target_utilization_percent"
    scope = sorted(set(report["target_ids"]))
    # На n+1 может появиться другой инцидент. Без привязки к узлам общий максимум
    # (в том числе из старого формата) нельзя приписать целям этого выпуска.
    if target_metric not in names or target_metric in unavailable_metrics or not set(scope).issubset(target_ranges or {}):
        scope = []
    report["target_utilization_ids"] = scope
    report["target_load_assumption"] = "unavailable"
    metrics = [name for name in CONSEQUENCE_METRICS
               if name in names and name not in unavailable_metrics and (name != target_metric or scope)]
    indices = [names.index(name) for name in metrics]
    block = operator[np.ix_(indices, indices)]
    p = energy_matrix[np.ix_(indices, indices)]
    base, scale = reference[indices], scales[indices]
    z = current[indices]
    z_previous = previous[indices]
    target_index = None
    if scope:
        target_index = metrics.index(target_metric)
        retention = block[target_index, target_index]
        previous_loads = {} if target_metric in previously_unavailable_metrics else (previous_target_ranges or {})
        continuation_is_unambiguous = due["continued"] and not report.get("ambiguous_observation")
        floor, first_load, hold = _target_load_projection(
            report, scope, target_ranges, previous_loads, server_reference_cpu or {}, retention,
            server_peak_histories or {}, due["evidence"] if continuation_is_unambiguous else (), horizon_steps)
        report["target_load_ranges_percent"] = {t: list(target_ranges[t]) for t in scope}
        observed = max(target_ranges[t][1] for t in scope)
        z[target_index] = (observed - base[target_index]) / scale[target_index]
        earlier = max(previous_loads[t][1] for t in scope) if set(scope) <= previous_loads.keys() else observed
        z_previous[target_index] = (earlier - base[target_index]) / scale[target_index]
    continuation = due["continued"]
    # Потери, доставка и классы SLA относятся ко всей сети. При нескольких
    # выпусках их проекция использует одно и то же наблюдение о продолжении.
    if network_continued is None:
        network_continued = continuation
    impulse = z - block @ z_previous
    forcing = impulse.copy() if network_continued else np.zeros_like(z)
    if target_index is not None:
        forcing[target_index] = impulse[target_index] if continuation else 0.
    if previously_unavailable_metrics:
        forcing[np.isin(metrics, list(previously_unavailable_metrics))] = 0.
    projected, sustained, free = z.copy(), z.copy(), z.copy()
    upper = np.asarray([np.inf if name == "EDGE.utilization.mean" else
                        100. if name.endswith("_percent") else 1. for name in metrics])
    eigenvalues = np.linalg.eigvals(block)
    radius = float(np.max(np.abs(eigenvalues), initial=0.))
    report["metric_scope"] = {"target": [target_metric] if scope else [],
                              "network": [name for name in metrics if name != target_metric]}
    report["spectrum"] = {
        "metric_names": metrics, "operator_revision": revision, "spectral_radius": radius,
        "eigenvalues": [{"real": float(x.real), "imaginary": float(x.imag)} for x in eigenvalues],
    }
    energy = float(z @ p @ z)
    free_next = block @ z
    report["lyapunov_stability_factor"] = float(free_next @ p @ free_next) / energy if energy > 0. else None
    report["forcing_assumption"] = "last_observed_disturbance_one_interval" if continuation else "unforced_recovery"
    report["network_forcing_assumption"] = ("last_observed_disturbance_one_interval"
                                            if network_continued else "unforced_recovery")
    report["observation_cutoff_seconds"] = report["issued_time_seconds"]
    paths = {}
    if window is not None:
        report["window"], paths = window
    meta = report.get("window", {})
    loss = "OBS.legitimate_loss_ratio"
    delivery = "OBS.legitimate_delivery_ratio"
    update_loss = (step_seconds == 2 and "loss_increment" in meta
                   and loss in metrics and delivery in metrics)
    max_pressure = 0.
    for h in range(1, horizon_steps + 1):
        projected = block @ projected
        if h == 1:
            projected += forcing
        if target_index is not None:
            load = np.max(floor + (first_load - floor) * retention ** np.maximum(0, h - hold))
            projected[target_index] = (load - base[target_index]) / scale[target_index]
        sustained = block @ sustained + forcing
        free = block @ free
        # Смесь читается на выходе. Подмешивание её в K на следующем
        # шаге изменило бы и дальний прогноз за пределом окна.
        estimate = projected.copy()
        for name, path in paths.items():
            if name not in metrics or h > len(path):
                continue
            idx = metrics.index(name)
            size = report["window"]["sla_window_steps"].get(name)
            weight = (size - h) / (size - 1) if size and size > 1 else 1.
            estimate[idx] += weight * (path[h - 1] - estimate[idx])
        values = np.clip(base + estimate * scale, 0., upper)
        # На выходе SLA выделяем медленное восстановление только после
        # двух плохих замеров. Обучение и свободный прогноз остаются общими.
        for name in meta.get("sla_window_steps", {}):
            if name not in metrics:
                continue
            idx = metrics.index(name)
            deficit = -z[idx] * scale[idx]
            correction = slow_deficit(deficit, -z_previous[idx] * scale[idx],
                                      meta.get("service_count"), block[idx, idx], h)
            available = max(0., values[idx] - (base[idx] - deficit))
            values[idx] -= min(correction, available)
        if update_loss:
            idx = metrics.index(loss)
            if h == 1:
                front = base[idx] + (z[idx] + meta["loss_increment"]) * scale[idx]
                transient = front - values[idx]
                meta["first_loss_correction_ratio"] = float(transient)
            values[idx] = np.clip(values[idx] + transient * .5 ** (h - 1), 0., 1.)
            values[metrics.index(delivery)] = 1. - values[idx]
        sustained_values = np.clip(base + sustained * scale, 0., upper)
        free_values = np.clip(base + free * scale, 0., upper)
        row = dict(zip(metrics, map(float, values)))
        for name, value in row.items():
            if name == "EDGE.utilization.mean":
                continue
            pressure = value / 100. if name.endswith("_percent") else value if "loss" in name else 1. - value
            max_pressure = max(pressure, max_pressure)
        report["horizons"].append({
            "horizon_seconds": h * step_seconds, "target_step": report["issued_step"] + h,
            "target_time_seconds": report["issued_time_seconds"] + h * step_seconds,
            "metrics": row, "sustained_metrics": dict(zip(metrics, map(float, sustained_values))),
            "unforced_metrics": dict(zip(metrics, map(float, free_values))),
        })
    report["consequence_pressure"] = max_pressure
    report["interpretation"] = interpret_incident(due["evidence"], step_seconds=step_seconds,
                                                  spectral_radius=radius)


def issued_incident_cases(snapshot):
    """Вернуть планы по наблюдаемым эпизодам, включая старые снимки с одним выпуском."""
    forecast = snapshot.get("incident_forecast", {})
    if "cases" in forecast:
        return forecast["cases"]
    if forecast.get("status") != "issued":
        return []
    arbitrator = snapshot.get("arbitrator", {})
    return [{**forecast, "recommendation": arbitrator.get("recommendation", {}),
             "source_confirmed": arbitrator.get("trigger_card", {}).get("source_confirmed", False)}]
