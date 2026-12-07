"""Разбор уже замеченного инцидента по измерениям датчика и его очереди."""

from __future__ import annotations

import math
from collections import Counter, defaultdict

from .attack_signatures import (
    FEATURE_GROUPS, POWER_CONTROL_THRESHOLD, SIGNATURE_COLUMNS, TECHNIQUE_BY_KIND, flood_fields, match_attack_signature,
)
from .attacks import MITRE_TACTICS_BY_TECHNIQUE


QUEUE_FIELDS = ("mean_queue_packets", "mean_delay_ms", "utilization_ratio")
SENSOR_FIELDS = (set(SIGNATURE_COLUMNS) | {
    name for alternatives in FEATURE_GROUPS.values() for group in alternatives for name in group
} | {"power_control_anomaly_ratio", "power_voltage_sag_ratio"}) - {
    "power_observation_ratio", "channel_volume_threshold_exceeded", "inferred_attempt_rate_per_account_per_second",
}
QUEUE_TECHNIQUES = {"T1498.001", "T1498.002", "T1499.001", "T1499.002", "T1499.003"}

# Соответствия этапам Kill Chain — только интерпретация локальных признаков.
CHAIN_STAGES = {
    "reconnaissance": ("Разведка", {"T1046"}),
    "weaponization": ("Подготовка средств", set()),
    "delivery": ("Доставка", set()),
    "exploitation": ("Эксплуатация", {"T1068", "T1204"}),
    "installation": ("Установка", set()),
    "command_control": ("Командование и управление", set()),
    "actions_on_objectives": ("Действия для достижения цели",
                              QUEUE_TECHNIQUES | {"T1041", "T1464", "T0831"}),
}


def _measurements(values, fields):
    return {name: float(value) for name, value in values.items()
            if name in fields and isinstance(value, (int, float)) and math.isfinite(value)
            and value >= 0}


def distinct_sensor_readings(observations):
    """Одинаковые показания одного узла за шаг учитываются один раз, без меток сценария."""
    readings = {}
    for row in observations:
        target = row.get("sensor_node_id")
        values = row.get("signals") or {}
        if not target or not isinstance(values, dict):
            continue
        signals = _measurements(values, SENSOR_FIELDS)
        target = str(target)
        key = target, tuple(sorted(signals.items()))
        readings[key] = {"sensor_node_id": target, "signals": signals}
    return [readings[key] for key in sorted(readings)]


def observation_channel(target, signals):
    """Различить каналы по месту измерения и наблюдаемым ненулевым признакам."""
    return str(target), tuple(sorted(key for key, value in signals.items() if value > 0))


def observed_node_metrics(runtime_state, targets):
    """Именованные показания выбранных узлов в полном или компактном снимке."""
    runtime = runtime_state or {}
    if "nodes" in runtime:
        return {str(node["id"]): node["metrics"] for node in runtime["nodes"] if str(node["id"]) in targets}
    return {str(target): dict(zip(runtime["vertex_metric_names"], vector))
            for target, vector in zip(runtime.get("node_ids", ()), runtime.get("vertex_vectors", ()))
            if str(target) in targets}


def capture_incident_evidence(observations, runtime_state, model, *, target_ids=(), step_index=None):
    """Скопировать доступные на шаге обнаружения значения для конкретных датчиков."""
    samples = distinct_sensor_readings(observations)
    measured = {str(item["sensor_node_id"]) for item in samples}
    samples.extend({"sensor_node_id": target} for target in sorted(set(target_ids) - measured))
    queues = observed_node_metrics(runtime_state, {str(item["sensor_node_id"]) for item in samples})
    evidence = []
    for item in samples:
        target = str(item["sensor_node_id"])
        level = model.graph.nodes[target].get("level") if model is not None and target in model.graph else None
        evidence.append({
            "target_id": target, "level": level, "step_index": step_index,
            "signals": item.get("signals", {}),
            "queue_evidence": _measurements(queues.get(target, {}), QUEUE_FIELDS),
        })
    return evidence


def refresh_incident_evidence(evidence, observations, runtime_state, model, *, step_index):
    """Добавить отсчёт n+1 только при однозначном сопоставлении каналов."""
    def channel(row):
        return observation_channel(row["target_id"], row["signals"])

    targets = {row["target_id"] for row in evidence}
    current = capture_incident_evidence(
        [item for item in observations if str(item.get("sensor_node_id")) in targets],
        runtime_state, model, step_index=step_index,
    )
    old_counts = Counter(channel(row) for row in evidence)
    by_channel = defaultdict(list)
    for row in current:
        by_channel[channel(row)].append(row)
    result = []
    for old in evidence:
        key = channel(old)
        candidates = by_channel[key]
        if old_counts[key] == 1 and len(candidates) == 1 and old["step_index"] == step_index - 1:
            result.append({**candidates[0], "previous_signals": old["signals"]})
        else:
            result.append(old)
    return result


def _classify(row, step_seconds, spectral_radius):
    signals, queue = row["signals"], row["queue_evidence"]
    history = [row["previous_signals"]] if "previous_signals" in row else []
    match = match_attack_signature(signals, history=history, step_seconds=step_seconds) or {}
    matching_kinds = match.get("matching_kinds", [])
    scores = dict(match.get("weighted_technique_scores", {}))
    if "power_attack" in matching_kinds and signals.get("power_control_anomaly_ratio", 0) >= POWER_CONTROL_THRESHOLD:
        scores["T0831"] = min(1.0, signals["power_control_anomaly_ratio"] / (2 * POWER_CONTROL_THRESHOLD))
    # q/(q+1 пакет) — насыщаемая мера длины очереди. За один шаг её вклад
    # дисконтирует ограниченный спектральный радиус используемого оператора.
    # При q=1 и радиусе 0,8 вес очереди для перегрузки равен 0,10.
    q = queue.get("mean_queue_packets", 0.0)
    queue_weight = 0.25 * min(1.0, spectral_radius) * (q / (1.0 + q))
    weights = {"unknown": 1.0}
    mask_weights = {}
    for technique, score in scores.items():
        weight = queue_weight if technique in QUEUE_TECHNIQUES else 0.0
        mask_weights[technique] = {"sensor": 1.0 - weight, "queue": weight}
        # Адамарово произведение (веса × признаки); суммируются две координаты.
        support = (1.0 - weight) * score + weight
        # Заданные отношения правдоподобия [1/4, 4], одинаковые априорные веса.
        weights[technique] = (1.0 + 3.0 * support) / (1.0 + 3.0 * (1.0 - support))
    # Общий всплеск пакетов объясним также отражением, SYN или нагрузкой на
    # службу. У общей альтернативы остаётся доля, ещё не объяснённая ими.
    if "T1498.001" in weights:
        specific = max((scores[t] for t in QUEUE_TECHNIQUES - {"T1498.001"} if t in scores), default=0.0)
        weights["T1498.001"] *= 1.0 - specific
    total = math.fsum(weights.values())
    probabilities = {key: value / total for key, value in weights.items()}
    candidates = sorted(scores, key=lambda key: (-weights[key], key))
    winner = candidates[0] if candidates else None
    if winner is not None and weights[winner] <= max(value for key, value in weights.items() if key != winner):
        winner = None
    kind = "unknown_degradation_or_attack"
    if winner == "T0831":
        kind = "power_attack"
    elif winner:
        kind = next(k for k in matching_kinds if TECHNIQUE_BY_KIND.get(k) == winner)
    elif len(matching_kinds) == 1 and match.get("kind") in {"power_attack", "bgp_hijack"}:
        kind = match["kind"]
    return {
        **row, "kind": kind, "technique_id": winner, "mitre_technique_candidates": candidates,
        **flood_fields(kind, signals.get("observed_ingress_count", 0.0)),
        "technique_probabilities": probabilities, "hadamard_weights": mask_weights,
        "sensor_signature_kind": match.get("kind"), "sensor_mask_scores": scores,
        "mitre_tactic_id": MITRE_TACTICS_BY_TECHNIQUE.get(winner),
    }


def interpret_incident(evidence, *, step_seconds, spectral_radius):
    """Ранжировать гипотезы по наблюдениям, доступным к моменту выдачи прогноза."""
    if not math.isfinite(spectral_radius) or spectral_radius < 0:
        raise ValueError("Спектральный радиус должен быть конечным и неотрицательным")
    rows = [_classify(item, step_seconds, spectral_radius) for item in evidence]
    chain = []
    for stage, (label, techniques) in CHAIN_STAGES.items():
        for row in rows:
            if row["technique_id"] in techniques:
                chain.append({
                    "stage": stage, "label_ru": label, "status": "hypothesis",
                    "step_index": row["step_index"], "level": row["level"],
                    "target_id": row["target_id"], "technique_id": row["technique_id"],
                    "observed_values": row["signals"],
                })
        if not any(item["stage"] == stage for item in chain):
            chain.append({"stage": stage, "label_ru": label, "status": "unknown"})
    return {
        "classifications": rows, "kill_chain": chain, "probability_is_calibrated": False,
        "probability_model": "equal_priors_normalized_engineering_likelihoods_with_unknown",
    }


def observed_target_load_ranges(attack_state: dict) -> dict[str, tuple[float, float]] | None:
    """Минимум и максимум одновременных оценок каждого узла в процентах ресурса."""
    if "target_observations" not in attack_state:
        return None
    rows = attack_state["target_observations"]
    if not isinstance(rows, (list, tuple)):
        return {}
    loads = {}
    invalid_targets = set()
    for row in rows:
        if not isinstance(row, dict):
            return {}
        target = row.get("target_id")
        if not isinstance(target, str) or not target.strip():
            return {}
        value = row.get("estimated_resource_utilization_percent")
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value <= 100:
            invalid_targets.add(target)
            continue
        low, high = loads.get(target, (value, value))
        loads[target] = (min(low, value), max(high, value))
    return {node: bounds for node, bounds in loads.items() if node not in invalid_targets}


def observed_target_loads(attack_state: dict) -> dict[str, float] | None:
    """Максимум по узлу. У старого снимка без поля область измерений неизвестна."""
    ranges = observed_target_load_ranges(attack_state)
    return {node: high for node, (_, high) in ranges.items()} if ranges is not None else None


def target_saturation(bounds):
    """Согласие показаний узла о достижении 100%: True, False или нет уверенного ответа."""
    if bounds is None:
        return None
    low, high = bounds
    if high < 100.:
        return False
    return True if low == 100. else None
