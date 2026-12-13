"""Локальная очистка и диагностика текущей телеметрии без глобального тензора."""

from __future__ import annotations

import numpy as np

from .kalman import (cholesky_sigma_points, validate_noise_variances,
                     DEFAULT_PROCESS_VARIANCE, DEFAULT_MEASUREMENT_VARIANCE)
from .runtime_metrics import VERTEX_METRICS, EDGE_METRICS
from .constants import MINIMUM_COVARIANCE_SAMPLES
from .queue_ukf import QUEUE_AXES, QueueUKF


# Маски — инженерные гипотезы стенда, а не сигнатуры, заданные MITRE.
# Нет измерений аутентификации/напряжения в этих осях: соответствующие
# техники остаются в отдельном канале наблюдений, без выдуманных признаков.
TRAFFIC_MASKS = {
    "T1498.001": {"normal_arrival_rate_pps", "utilization_ratio", "mean_queue_packets",
                  "mean_delay_ms", "delay_variance_ms2", "speed_mbps", "loss_probability",
                  "destroyed_packet_fraction", "file_drop_fraction"},
    "T1498.002": {"utilization_ratio", "mean_queue_packets", "mean_delay_ms",
                  "speed_mbps", "loss_probability", "destroyed_packet_fraction", "file_drop_fraction"},
    "T1499.001": {"utilization_ratio", "mean_queue_packets", "buffer_memory_mib",
                  "syn_ack_fraction", "mean_delay_ms", "destroyed_packet_fraction"},
}
PRESERVED = {"attack_profile", "negative_arrival_rate_pps", "destroyed_packet_fraction",
             "loss_probability", "file_drop_fraction", "syn_ack_fraction", "reliability_ratio"}
INNOVATION_CHI_SQUARE_THRESHOLD = 24.7
# Квантили χ²(0,999) при полном ранге S. Для дискретных поступлений
# это ориентир, фактическую частоту отказа проверяем на отдельных прогонах.
CHI_SQUARE_LIMITS = {4: 18.46682695290317, 5: 20.515005652432873, 8: 26.12448155837614}
INNOVATION_COVARIANCE_RATIO_LIMIT = 9.0
FILTER_STATUS_CODES = {
    "updated": 0, "innovation_rejected": 1, "non_nominal_passthrough": 2, "covariance_warning": 3,
}


def is_smoothable_metric(name: str) -> bool:
    """Признаки угроз и качества услуги проходят точно, включая оси уровней."""
    metric = name.lower()
    return not PRESERVED.intersection(metric.split(".")) and not any(part in metric for part in (
        "loss", "drop", "destroy", "attack", "sla", "authentication", "syn_",
        "voltage", "power_control", "battery_discharge", "energy_reserve",
    ))


def _axes(state, kind):
    """Одинаковые оси для подробного и компактного экспорта пакетов."""
    if kind == "vertices":
        names = tuple(state["vertex_metric_names"])
        if "nodes" in state:
            rows = [(str(n["id"]), [n["metrics"][m] for m in names]) for n in state["nodes"]]
        else:
            rows = list(zip(state["node_ids"], state["vertex_vectors"]))
    else:
        names = tuple(state["edge_metric_names"])
        if "edges" in state:
            rows = [(tuple(sorted((e["source"], e["target"]))),
                     [e["metrics"][m] for m in names]) for e in state["edges"]]
        else:
            rows = [(tuple(sorted(e)), v) for e, v in zip(state["edge_ids"], state["edge_vectors"])]
    rows.sort(key=lambda row: row[0])
    values = np.asarray([row[1] for row in rows], dtype=float).reshape(len(rows), len(names))
    return names, tuple(row[0] for row in rows), values


def _jitter_available(state, ids):
    """Маска в порядке осей фильтра. У старых снимков нет метаданных пропусков."""
    if "edges" in state:
        available = {tuple(sorted((e["source"], e["target"]))): e.get("jitter_origin") != "not_configured"
                     for e in state["edges"]}
    elif "edge_jitter_available" in state:
        available = {tuple(sorted(edge)): valid for edge, valid in
                     zip(state["edge_ids"], state["edge_jitter_available"], strict=True)}
    else:
        return np.ones(len(ids), dtype=bool)
    return np.array([available[key] for key in ids], dtype=bool)


def _innovation_covariance_ratio(block, whitened, accepted):
    """Максимальная диагональ выборочной ковариации белых невязок.

    Стандартизованные невязки уже делены на √S; при согласованной модели
    их дисперсия около 1. Например, [3, -3, 3, -3] даёт 12.
    """
    count = block["window_count"]
    mean = block["window_mean"]
    m2 = block["window_m2"]
    sample = whitened[accepted][:, block["smoothable"]]
    count[accepted] += 1
    delta = sample - mean[accepted]
    mean[accepted] += delta / count[accepted, None]
    m2[accepted] += delta * (sample - mean[accepted])
    ratio = np.max(m2, axis=1, initial=0.) / np.maximum(count - 1, 1)
    return np.where(accepted & (count >= MINIMUM_COVARIANCE_SAMPLES), ratio, 0.)


class LocalObservationFilter:
    """Локальный UKF для очередей абонентов, линейный фильтр прочих осей.

    Нормировка относительно неизменяемого t0: масштаб max(|t0|, 1).
    Q=1e-4 и R=2.5e-3 относятся к квадрату нормированных единиц за шаг.
    Корреляции разных объектов не предполагаются; матрица сети не строится.
    """

    def __init__(self, reference, *, model=None, step_seconds=2, process_variance=DEFAULT_PROCESS_VARIANCE,
                 measurement_variance=DEFAULT_MEASUREMENT_VARIANCE):
        validate_noise_variances(process_variance, measurement_variance)
        if (isinstance(step_seconds, bool) or not isinstance(step_seconds, (int, np.integer))
                or step_seconds <= 0):
            raise ValueError("Период наблюдений должен быть положительным целым числом секунд")
        self.step_seconds = int(step_seconds)
        self.process_variance = process_variance
        self.measurement_variance = measurement_variance
        self.last_step = -1
        self.previous_mode = "nominal"
        self.blocks = {}
        for kind, expected in (("vertices", VERTEX_METRICS), ("edges", EDGE_METRICS)):
            names, ids, values = _axes(reference, kind)
            if names != expected or not np.isfinite(values).all():
                raise ValueError("Изменились имена или значения локальных показателей")
            smoothable = np.asarray([is_smoothable_metric(name) for name in names])
            window_shape = (len(ids), int(np.count_nonzero(smoothable)))
            observed = np.ones_like(values, dtype=bool)
            if kind == "edges":
                observed[:, names.index("jitter_ms")] = _jitter_available(reference, ids)
            dimensions = (observed & smoothable).sum(axis=1)
            dimension = int(dimensions.max()) if len(ids) else window_shape[1]
            limits = CHI_SQUARE_LIMITS if model is not None else {}
            thresholds = np.array([limits.get(n, INNOVATION_CHI_SQUARE_THRESHOLD) for n in dimensions])
            self.blocks[kind] = dict(names=names, ids=ids, reference=values.copy(),
                                     scale=np.maximum(np.abs(values), 1.0),
                                     smoothable=smoothable, observed=observed,
                                     dimension=dimension, dimensions=dimensions, thresholds=thresholds,
                                     threshold=limits.get(dimension, INNOVATION_CHI_SQUARE_THRESHOLD),
                                     continuous=np.asarray([name != "attack_profile" for name in names]),
                                     mean=np.zeros_like(values), variance=np.zeros_like(values),
                                     window_count=np.zeros(len(ids), dtype=int),
                                     window_mean=np.zeros(window_shape),
                                     window_m2=np.zeros(window_shape))
        self.queue_filter = None
        if model is not None:
            self.queue_filter = QueueUKF(self.blocks["vertices"], model.graph, self.step_seconds)
            self.blocks["edges"]["derived_reliability"] = np.array([
                "reliability_ratio" not in model.graph.edges[edge]
                for edge in self.blocks["edges"]["ids"]
            ], dtype=bool)

    def analyze(self, observation, *, nominal: bool, step_index: int | None = None,
                event_active: bool = False, diagnostic_masks=True):
        step_index = self.last_step + 1 if step_index is None else step_index
        if step_index <= self.last_step:
            raise ValueError("Шаг локального наблюдения должен расти")
        blocks = {}
        for kind, block in self.blocks.items():
            names, ids, raw = _axes(observation, kind)
            if names != block["names"] or ids != block["ids"] or not np.isfinite(raw).all():
                raise ValueError("Локальные оси должны совпадать с t0")
            blocks[kind] = raw
        if event_active:
            mode = "event"
        else:
            mode = "nominal" if nominal else "degraded"
        nominal = mode == "nominal"
        result = {"model": ("local_finite_queue_ukf" if self.queue_filter is not None
                            else "local_diagonal_cholesky_random_walk"),
                  "applied_to_nominal_observation": nominal,
                  "mask_origin": "engineering_hypotheses_not_mitre_calibration",
                  "decision_role": "innovation_and_hausdorff_observation",
                  "unsupported_local_techniques": ["T1110.001", "T0831"],
                  "innovation_chi_square_threshold": self.blocks["vertices"]["threshold"],
                  "gate_calibration": ("chi_square_0.999_by_smoothable_dimension"
                                       if self.queue_filter is not None else "fixed_engineering_threshold"),
                  "step_seconds": self.step_seconds,
                  "process_variance": self.process_variance,
                  "measurement_variance": self.measurement_variance,
                  "filter_status_codes": dict(FILTER_STATUS_CODES),
                  "window": {
                      "step_index": step_index,
                      "observation_mode": mode,
                      "previous_observation_mode": self.previous_mode,
                      "global_reset_reasons": [],
                      "reset_policy": "after_incident_forecast",
                      "minimum_covariance_samples": MINIMUM_COVARIANCE_SAMPLES,
                      "innovation_covariance_ratio_limit": INNOVATION_COVARIANCE_RATIO_LIMIT,
                  }}
        detailed = "nodes" in observation
        for kind, block in self.blocks.items():
            result[kind] = self._analyze_block(
                block, blocks[kind], nominal=nominal, diagnostic_masks=diagnostic_masks, detailed=detailed,
                reference_step=step_index == 0 and np.array_equal(blocks[kind], block["reference"]),
            )
        self.last_step = step_index
        self.previous_mode = mode
        return result

    def reset_after_forecast(self, report):
        """Очистить статистику невязок после выдачи, сохранив оценку и дисперсию Калмана."""
        if report["window"]["step_index"] != self.last_step:
            raise ValueError("Для сброса нужен отчёт текущего наблюдения")
        for block in self.blocks.values():
            for key in ("window_count", "window_mean", "window_m2"):
                block[key].fill(0)
        report["window"]["global_reset_reasons"] = ["post_incident_forecast"]

    def _analyze_block(self, block, raw, *, nominal, diagnostic_masks, detailed, reference_step=False):
        names, ids = block["names"], block["ids"]
        z = (raw - block["reference"]) / block["scale"]
        prior = block["variance"] + self.process_variance
        innovation = np.where(block["observed"], z - block["mean"], 0.)
        # L=diag(sqrt(P+Q+R)); махаланобисова длина ||L^-1 (M ⊙ y)||.
        root = np.sqrt(prior + self.measurement_variance)
        whitened = innovation / root
        queue = self.queue_filter if block is self.blocks["vertices"] else None
        # Эталон t0 задан точно. Пуассоновская выборка начинается со следующего шага.
        use_queue = queue is not None and not reference_step and bool(len(queue.rows))
        if use_queue:
            prediction = queue.predict(z, self.process_variance, self.measurement_variance)
            innovation[queue.index] = prediction.innovation
            whitened[queue.index] = prediction.whiten(prediction.innovation)
        mask_scores = {}
        scores = np.zeros(len(ids))
        for technique, metrics in (TRAFFIC_MASKS.items() if diagnostic_masks else ()):
            mask = np.asarray([name in metrics for name in names], dtype=bool)
            masked = whitened * mask
            if use_queue:
                # Сначала маска в осях датчика, затем решение с общим L.
                masked[queue.index] = prediction.whiten((innovation * mask)[queue.index])
            distances = np.linalg.norm(masked, axis=1)
            mask_scores[technique] = distances
            scores = np.maximum(scores, distances)
        enabled = block["smoothable"]
        chi_square = np.sum(whitened[:, enabled] ** 2, axis=1)
        rejected = nominal & (chi_square > block["thresholds"])
        accepted = nominal & ~rejected
        covariance_ratio = _innovation_covariance_ratio(block, whitened, accepted)
        covariance_warning = covariance_ratio > INNOVATION_COVARIANCE_RATIO_LIMIT
        approved = accepted & ~covariance_warning
        update = approved[:, None] & enabled & block["observed"]
        linear = update.copy()
        if queue is not None:
            linear[queue.index] = False
        if use_queue:
            queue.correct(prediction, block, approved)
        gain = prior / (prior + self.measurement_variance)
        # Отбрасывается обновление оценки, наблюдение остаётся в снимке.
        block["mean"][linear] += (gain * innovation)[linear]
        block["variance"][linear] = ((1 - gain) * prior)[linear]
        filtered = np.where(update, block["mean"], z)
        # Одно и то же преобразование применяется к текущему и эталонному состоянию.
        # После центрирования все точки t0 имеют вектор 0. При положительной
        # цене несовпадения меток текущее состояние ближе всего к своей метке
        # в t0, обратное направленное расстояние не больше прямого.
        continuous = block["continuous"]
        state_distances = np.zeros(len(ids))
        if ids:
            geometry = np.where(block["observed"], z / root, 0.)
            if use_queue:
                geometry[queue.index] = prediction.whiten(z[queue.index])
            if "derived_reliability" in block:
                geometry[block["derived_reliability"], names.index("reliability_ratio")] = 0.
            state_distances = np.linalg.norm(geometry[:, continuous], axis=1)
        joint = (chi_square > block["thresholds"]) & (state_distances**2 > block["thresholds"])
        # Только изменившиеся объекты: ограниченный набор для разбора.
        priority = np.maximum(scores, np.sqrt(chi_square))
        priority = np.maximum(priority, np.where(covariance_warning, np.sqrt(covariance_ratio), 0.))
        selected = [i for i in np.argsort(-priority, kind="stable") if priority[i] > 1e-12][:5]
        top = []
        for i in selected:
            # Все оси сохранены; категорические/защищённые значения проходят
            # без сглаживания. R оставляет их неопределённость ненулевой.
            covariance = np.diag(np.where(update[i], block["variance"][i], 0.0)
                                 + self.measurement_variance)
            if use_queue and approved[i] and i in queue.row_index:
                row = queue.row_index[i]
                covariance[np.ix_(QUEUE_AXES, QUEUE_AXES)] = (
                    queue.observation_covariance[row] + queue.count_covariance[row]
                    + self.measurement_variance * np.eye(len(QUEUE_AXES)))
            points, weights = cholesky_sigma_points(filtered[i], covariance)
            points[:, ~block["observed"][i]] = filtered[i, ~block["observed"][i]]
            # Код категории не является непрерывным измерением. Проекция
            # фиксирует его во всех точках; соответствующая пара совпадёт
            # с центром, а дисперсия этой координаты станет нулевой.
            if "attack_profile" in names:
                category = names.index("attack_profile")
                points[:, category] = filtered[i, category]
            top.append({"entity_id": ids[i], "maximum_mask_distance": float(scores[i]),
                        "innovation_chi_square_threshold": float(block["thresholds"][i]),
                        "mahalanobis_to_t0": float(state_distances[i]),
                        "innovation_chi_square": float(chi_square[i]),
                        "innovation_update_rejected": bool(rejected[i]),
                        "innovation_covariance_ratio": float(covariance_ratio[i]),
                        "covariance_warning": bool(covariance_warning[i]),
                        "mask_distances": {k: float(v[i]) for k, v in mask_scores.items()},
                        "filtered_normalized_vector": filtered[i].tolist(),
                        "sigma_points": points.tolist(), "sigma_weights": weights.tolist()})
        status = np.full(len(ids), FILTER_STATUS_CODES["non_nominal_passthrough"], dtype=int)
        status[accepted] = FILTER_STATUS_CODES["updated"]
        status[rejected] = FILTER_STATUS_CODES["innovation_rejected"]
        status[covariance_warning] = FILTER_STATUS_CODES["covariance_warning"]
        result = {
            "entity_count": len(ids), "entity_ids": ids, "metric_names": list(names),
            "dimension": len(names), "sigma_point_count": 2 * len(names) + 1,
            "innovation_dimension": block["dimension"],
            "innovation_chi_square_threshold": block["threshold"],
            "joint_outlier_ids": [ids[i] for i in np.flatnonzero(joint)],
            "queue_ukf_entity_count": len(queue.rows) if queue is not None else 0,
            "queue_ukf_sigma_point_count": 5 if queue is not None else 0,
            "preserved_metric_names": [name for name, smooth in zip(names, enabled) if not smooth],
            "filter_status_by_entity": status.tolist(),
            "innovation_chi_square_by_entity": chi_square.round(6).tolist(),
            "innovation_rejected_entity_count": int(np.count_nonzero(rejected)),
            "covariance_warning_entity_count": int(np.count_nonzero(covariance_warning)),
            "hausdorff_mahalanobis_to_t0": float(np.max(state_distances, initial=0.0)),
            "maximum_mask_distance": float(np.max(scores, initial=0.0)),
            "top_deformed_entities": top,
            "filtered_normalized_rms": float(np.sqrt(np.mean(filtered ** 2))) if ids else 0.0,
        }
        if np.any(block["dimensions"] != block["dimension"]):
            result["innovation_dimension_by_entity"] = block["dimensions"].tolist()
            result["innovation_chi_square_threshold_by_entity"] = block["thresholds"].tolist()
        if detailed:
            result["filtered_normalized_vectors"] = filtered.tolist()
        return result
