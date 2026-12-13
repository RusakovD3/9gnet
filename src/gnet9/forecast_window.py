"""Короткое окно наблюдений и совместная динамика обычной нагрузки."""

from collections import deque

import numpy as np

from .constants import SLA_COMPLIANCE_METRICS
from .flow_pulse import pulse_increments


LOAD_AXES = ("L1.traffic_intensity_rho.mean", "OBS.normal_arrival_rate_pps", "EDGE.utilization.mean")
RIDGE = 1e-4
MAX_NORM = .995


def slow_deficit(current, previous, service_count, retention, step):
    """Добавка к дефициту SLA в долях, h ≥ 1, 0 < K < 1.

    Половину повторившегося дефицита в пределах средней доли одной
    услуги переносим с K на K**(1/4). При h=1 обе моды равны единице.
    Для дефицита 0,1 и K=1/16 на втором шаге добавка равна 0,021875.
    """
    if not service_count or not 0 < retention < 1:
        return 0.
    shared = max(0., min(current, previous, 1. / service_count))
    age = step - 1
    return .5 * shared * (retention ** (age / 4) - retention ** age)


def window_length(rows):
    """Число отсчётов. Для общего прогноза при пересечении берём самый быстрый канал."""
    limits = {"T1498.001": 4, "T1498.002": 4, "T1499.001": 4, "T1529": 4,
              "T0831": 4, "T0813": 4, "T1046": 8, "T1110.001": 10, "T1041": 10}
    # При малом числе отсчётов датчик уже различает тип наблюдения,
    # хотя порога для гипотезы о технике ещё не достигнуто.
    channels = {"brute_force": 10, "exfiltration": 10, "network_discovery": 8}
    return min((limits.get(row.get("technique_id"), channels.get(row.get("sensor_signature_kind"), 6))
                for row in rows), default=6)


def coupled_operator(pairs):
    """Гребневая DMD на нормированных парах (x, y). Для X=I получаем Y/(1+ridge).

    Строки матриц X, Y — отсчёты. Ограничение операторной нормы сохраняет
    сжатие свободной динамики даже при неполном ранге входа.
    """
    x = np.stack([u for _, u, _ in pairs])
    y = np.stack([v for _, _, v in pairs])
    matrix = np.linalg.solve(x.T @ x + RIDGE * np.eye(x.shape[1]), x.T @ y).T
    return matrix / max(1., np.linalg.norm(matrix, 2) / MAX_NORM)


class ForecastWindow:
    def __init__(self):
        self.pairs = deque(maxlen=9)
        self.samples = deque(maxlen=10)

    def commit(self, step, names, previous, current):
        if all(name in names for name in LOAD_AXES):
            indices = [names.index(name) for name in LOAD_AXES]
            self.pairs.append((step, previous[indices], current[indices]))

    def observe(self, names, current, unavailable, adjacent):
        if not adjacent:
            self.samples.clear()
        self.samples.append({name: float(value) for name, value in zip(names, current)
                             if name not in unavailable})

    def project(self, rows, horizon, continued):
        """Прогноз в координатах отклонения от t0, без меток сценария.

        Для SLA возвращаем оценку по окну и её вес. На первом шаге
        сохраняется уровень выпуска. К концу окна вес уменьшается до
        нуля. Например, для четырёх замеров веса 1, 2/3, 1/3, 0.
        """
        length = window_length(rows)
        history = list(self.samples)[-length:]
        pairs = list(self.pairs)[1-length:]
        meta = {"requested": length, "observations": len(history), "training_end_steps": [],
                "load_axes": list(LOAD_AXES), "coupled_spectral_radius": None}
        paths = {}
        # Приращение в нормированных координатах. Разрыв запрещает
        # использовать последнее значение как соседнее измерение.
        loss = "OBS.legitimate_loss_ratio"
        if continued and len(history) >= 3 and all(loss in row for row in history[-3:]):
            a, b, c = (row[loss] for row in history[-3:])
            if c > b:
                first, _ = pulse_increments(c - b, b - a)
                meta["loss_increment"] = float(first)
        meta["sla_window_steps"] = {}
        for name in SLA_COMPLIANCE_METRICS.values():
            if name not in history[-1]:
                continue
            series = []
            for item in reversed(history):
                if name not in item:
                    break
                series.append(item[name])
            if len(series) < 2:
                continue
            size = min(len(series), horizon)
            meta["sla_window_steps"][name] = size
            # Старые исправные замеры до резкого ухудшения не должны
            # предсказывать немедленное восстановление услуги.
            paths[name] = [series[0]] * size
        if len(pairs) >= 3 and len(history) >= 2 and all(
                axis in sample for sample in history[-2:] for axis in LOAD_AXES):
            matrix = coupled_operator(pairs)
            meta.update(training_end_steps=[step for step, _, _ in pairs],
                        coupled_matrix=matrix.tolist(),
                        coupled_spectral_radius=float(max(abs(np.linalg.eigvals(matrix)))))
            before, z = (np.array([item[axis] for axis in LOAD_AXES]) for item in history[-2:])
            impulse = z - matrix @ before if continued else 0.
            edge = []
            for h in range(horizon):
                z = matrix @ z + (impulse if h == 0 else 0.)
                edge.append(z[-1])
            paths[LOAD_AXES[-1]] = edge
        return meta, paths
