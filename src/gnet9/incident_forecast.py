"""Обнаружение по текущей телеметрии и прогноз последствий на следующем отсчёте."""

from collections import Counter
from dataclasses import dataclass, field

import numpy as np
from .constants import CONSEQUENCE_METRICS
from .incident_analysis import (capture_incident_evidence, distinct_sensor_readings, interpret_incident,
                                observation_channel, refresh_incident_evidence)

def measured_signatures(attack_state):
    """На входе текущие показания датчиков. Сценарная разметка не задаёт детектирование."""
    rows = attack_state.get("signature_observations")
    if "signature_observations" not in attack_state:
        rows = [{"sensor_node_id": row.get("target_id"), "signals": row.get("sensor_signals")}
                for row in attack_state.get("events", ())]
    return [row for row in distinct_sensor_readings(rows or ()) if any(row["signals"].values())]


def geometric_alarm(local, *, degraded):
    """Для анонимного сигнала нужны ущерб услуге и отклонение по обеим локальным мерам."""
    if not local or not degraded:
        return []
    limit = local["innovation_chi_square_threshold"]
    targets = set()
    for kind in ("vertices", "edges"):
        block = local[kind]
        if block["hausdorff_mahalanobis_to_t0"] ** 2 <= limit:
            continue
        for row in block["top_deformed_entities"]:
            if row["innovation_chi_square"] > limit:
                entity = row["entity_id"]
                if kind == "edges":
                    targets.update(map(str, entity))
                else:
                    targets.add(str(entity))
    return sorted(targets)


@dataclass
class IncidentMonitor:
    previous_channels: Counter = field(default_factory=Counter)
    pending: dict | None = None
    last_step: int | None = None

    def observe(self, *, step, time, signatures, geometric_targets, local, runtime_state, model):
        if self.last_step is not None and step <= self.last_step:
            raise ValueError("Шаг наблюдения инцидента должен расти")
        if self.last_step is not None and step != self.last_step + 1:
            self.previous_channels.clear()
            self.pending = None
        self.last_step = step
        due = self.pending
        self.pending = None
        if due:
            due["evidence"] = refresh_incident_evidence(
                due["evidence"], signatures, runtime_state, model, step_index=step,
            )
        # Сравниваются каналы измерения, а не скрытые идентификаторы сценария.
        channels = Counter(observation_channel(row["sensor_node_id"], row["signals"]) for row in signatures)
        channels.update((target, ()) for target in set(geometric_targets))
        if due:
            due["continued"] = bool(due["channels"].intersection(channels))
        # При росте числа разных показаний одного канала нельзя достоверно связать
        # старую строку с новой. На следующую выдачу сохраняются все строки этой группы.
        new = set(channels - self.previous_channels)
        self.previous_channels = channels
        targets = sorted({target for target, _ in new})
        if new:
            observations = [row for row in signatures
                            if observation_channel(row["sensor_node_id"], row["signals"]) in new]
            self.pending = {
                "channels": new,
                "detected_step": step, "detected_time_seconds": time, "target_ids": targets,
                "evidence": capture_incident_evidence(observations, runtime_state, model,
                                                       target_ids=targets, step_index=step),
                "detection": {
                    "signature_sensor_ids": sorted({str(x["sensor_node_id"]) for x in observations}),
                    "geometric_target_ids": sorted(set(targets).intersection(geometric_targets)),
                    "hausdorff_mahalanobis_to_t0": max(local[k]["hausdorff_mahalanobis_to_t0"]
                                                       for k in ("vertices", "edges")) if local else None,
                    "maximum_innovation_chi_square": max(max(local[k]["innovation_chi_square_by_entity"], default=0.)
                                                         for k in ("vertices", "edges")) if local else None,
                },
            }
        status = "issued" if due else "pending" if new else "active" if channels else "monitoring"
        observation = due or self.pending or {}
        report = {
            "status": status, "detected_step": observation.get("detected_step"),
            "detected_time_seconds": observation.get("detected_time_seconds"),
            "issued_step": step if due else None, "issued_time_seconds": time if due else None,
            "target_ids": observation.get("target_ids", sorted({target for target, _ in channels})),
            "pending_target_ids": targets, "horizons": [], "detection": observation.get("detection"),
        }
        return report, due


def issue_consequences(report, due, *, names, reference, scales, current, previous, operator,
                       energy_matrix, revision, step_seconds, horizon_steps,
                       target_ranges=None, previous_target_ranges=None,
                       unavailable_metrics=(), previously_unavailable_metrics=()):
    """На нормированных координатах z[h+1] = K z[h] + u.

    При продолжающемся сигнале последний наблюдённый импульс u = z[n+1] − K z[n]
    действует на первом интервале. Далее сетевые показатели затухают свободно.
    Для нагрузки цели отдельно затухает превышение над нижней из её одновременных оценок.
    Например, K=0,85, z[n]=0,2 и z[n+1]=0,3 дают 0,385, затем 0,32725.
    Сценарии показывают постоянное воздействие и свободное затухание. Доли
    и проценты ограничиваются физической областью в исходных единицах.
    """
    target_metric = "OBS.maximum_target_utilization_percent"
    scope = sorted(set(report["target_ids"]))
    # На n+1 может появиться другой инцидент. Без привязки к узлам общий максимум
    # (в том числе из старого формата) нельзя приписать целям этого выпуска.
    if target_metric not in names or not set(scope).issubset(target_ranges or {}):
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
        low, high = np.asarray([target_ranges[t] for t in scope], dtype=float).T
        excess = high - low
        report["target_load_assumption"] = ("decaying_excess_above_concurrent_minimum"
                                            if np.any(excess) else "last_measured_level")
        report["target_load_ranges_percent"] = {t: list(target_ranges[t]) for t in scope}
        observed = float(high.max())
        z[target_index] = (observed - base[target_index]) / scale[target_index]
        earlier = (max(previous_target_ranges[t][1] for t in scope)
                   if previous_target_ranges and all(t in previous_target_ranges for t in scope) else observed)
        z_previous[target_index] = (earlier - base[target_index]) / scale[target_index]
    continuation = due["continued"]
    forcing = z - block @ z_previous if continuation else np.zeros_like(z)
    if previously_unavailable_metrics:
        forcing[np.isin(metrics, list(previously_unavailable_metrics))] = 0.
    projected, sustained, free = z.copy(), z.copy(), z.copy()
    upper = np.asarray([np.inf if name == "EDGE.utilization.mean" else
                        100. if name.endswith("_percent") else 1. for name in metrics])
    eigenvalues = np.linalg.eigvals(block)
    radius = float(np.max(np.abs(eigenvalues), initial=0.))
    report["spectrum"] = {
        "metric_names": metrics, "operator_revision": revision, "spectral_radius": radius,
        "eigenvalues": [{"real": float(x.real), "imaginary": float(x.imag)} for x in eigenvalues],
    }
    energy = float(z @ p @ z)
    free_next = block @ z
    report["lyapunov_stability_factor"] = float(free_next @ p @ free_next) / energy if energy > 0. else None
    report["forcing_assumption"] = "last_observed_disturbance_one_interval" if continuation else "unforced_recovery"
    report["observation_cutoff_seconds"] = report["issued_time_seconds"]
    max_pressure = 0.
    for h in range(1, horizon_steps + 1):
        projected = block @ projected
        if h == 1:
            projected += forcing
        if target_index is not None:
            # Перекрывающиеся воздействия дают несколько оценок одного узла.
            # Нижний уровень сохраняем, превышение затухает по той же временной шкале K.
            load = np.max(low + excess * block[target_index, target_index] ** h)
            projected[target_index] = (load - base[target_index]) / scale[target_index]
        sustained = block @ sustained + forcing
        free = block @ free
        values = np.clip(base + projected * scale, 0., upper)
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
