"""Локальный сигма-точечный фильтр конечных очередей абонентов."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .runtime_metrics import VERTEX_METRICS


QUEUE_METRICS = (
    "normal_arrival_rate_pps", "service_rate_pps", "utilization_ratio",
    "mean_queue_packets", "mean_delay_ms", "delay_variance_ms2", "buffer_memory_mib",
)
QUEUE_AXES = np.array([VERTEX_METRICS.index(name) for name in QUEUE_METRICS])


def queue_observation(arrival, service, negative, capacity, packet_mib):
    """Та же очередь, что в gelenbe_queue, сразу для массива сигма-точек.

    λ, μ, ν в пак/с, λ и ν ≥ 0, μ > 0. K ≥ 1 включает обслуживание.
    При λ=2, μ=ν=1, K=1 получаем 0,5 занятости, 0 ожидающих пакетов,
    время 500 мс и дисперсию 250 000 мс².
    """
    arrival, service, negative, capacity, packet_mib = np.broadcast_arrays(
        arrival, service, negative, capacity, packet_mib)
    if (not all(np.isfinite(a).all() for a in (arrival, service, negative, capacity, packet_mib))
            or np.any(arrival < 0) or np.any(service <= 0) or np.any(negative < 0)
            or np.any(capacity < 1) or np.any(capacity != np.floor(capacity)) or np.any(packet_mib < 0)):
        raise ValueError("Нужны λ и ν ≥ 0, μ > 0 и целая вместимость K ≥ 1")
    removal = service + negative
    rho = arrival / removal
    # Число пакетов перед принятым пакетом имеет веса ρ^n, 0 ≤ n < K.
    # При ρ>1 нумеруем в обратном порядке, чтобы не возводить ρ>1 в степень K.
    log_q = -np.abs(np.log(np.maximum(rho, np.finfo(float).tiny)))
    k = capacity.astype(float, copy=False)
    near_one = -k * log_q < .001
    a = np.where(near_one, -1., log_q)
    denom = -np.expm1(k * a)
    # Первая и вторая производные log Σ exp(na) по a = log q.
    first = np.exp(a) / -np.expm1(a)
    tail = np.exp(k * a) / denom
    waiting = first - k * tail
    variance = first * (1. + first) - k**2 * tail * (1. + tail)
    # Устраняем вычитание больших близких величин при ρ ≈ 1.
    near_variance = (k**2 - 1.) / 12.
    waiting = np.where(near_one, (k - 1.) / 2. + near_variance * log_q, waiting)
    variance = np.where(near_one, near_variance - (k**4 - 1.) * log_q**2 / 240., variance)
    # Для ρ=1 равновероятны все K+1 состояний.
    ratio_log = np.where(log_q == 0., -1., log_q)
    busy = np.minimum(rho, 1.) * np.expm1(k * ratio_log) / np.expm1((k + 1.) * ratio_log)
    busy = np.where(log_q == 0., k / (k + 1.), busy)
    waiting = np.where(rho > 1., k - 1. - waiting, waiting)
    queue = busy * waiting
    stage_ms = np.where(arrival > 0., 1000. / removal, 0.)
    delay = (waiting + 1.) * stage_ms
    delay_variance = (waiting + 1. + variance) * stage_ms**2
    return np.stack((arrival, service, busy, queue, delay, delay_variance, queue * packet_mib), axis=-1)


def _wire_count_distribution(kinds, rate, period):
    """Распределение числа пакетов за шаг вокруг фиксированного эталона.

    На входе средняя скорость в пак/с, длительность в секундах. Для DNS
    N запросов дают 2N пакетов, для TCP к N сегментам добавляется ceil(N/2)
    подтверждений. Открытие соединения из трёх пакетов было только на t0.
    """
    dns = kinds == "dns"
    tcp = np.isin(kinds, ("ftp", "live_streaming"))
    count = np.rint(rate * period)
    expected = np.where(dns, count / 2., np.where(tcp, np.floor((count - 3.) / 1.5), count))
    expected = np.maximum(expected, 0.)[:, None]
    # log p(n) = n log E[N] − log n! + const. Нормируем в окне вокруг моды.
    radius = int(np.ceil(10. * np.sqrt(expected.max(initial=0.)) + 12.))
    n = np.floor(expected) + np.arange(-radius, radius + 1)
    log_mass = n * np.log(np.maximum(expected, np.finfo(float).tiny))
    log_mass -= np.cumsum(np.log(np.maximum(n, 1.)), axis=1)
    log_mass[n < 0] = -np.inf
    weights = np.exp(log_mass - log_mass.max(axis=1, keepdims=True))
    weights /= weights.sum(axis=1, keepdims=True)
    n = np.maximum(n, 0.)
    wire = np.where(dns[:, None], 2. * n, np.where(tcp[:, None], n + np.ceil(n / 2.), n))
    return wire / period, weights


@dataclass
class QueuePrediction:
    innovation: np.ndarray
    root: np.ndarray
    prior: np.ndarray
    cross_covariance: np.ndarray

    def whiten(self, values):
        return np.linalg.solve(self.root, values[..., None])[..., 0]


class QueueUKF:
    """Два скрытых нормированных параметра λ, μ и семь совместных измерений.

    Q и R задаются в квадратах нормированных единиц. Разброс поступлений
    проецируется через очередь один раз при t0 и добавляется к R. Например,
    для одного DNS-запроса в секунду и шага 2 с Var(2N/2)/2² = 0,5.
    """

    def __init__(self, block, graph, period):
        ids = block["ids"]
        rows = [i for i, node in enumerate(ids) if graph.nodes[node].get("kendall_queue")
                and block["reference"][i, QUEUE_AXES[0]] > 0.]
        self.rows = np.array(rows, dtype=int)
        self.index = np.ix_(self.rows, QUEUE_AXES)
        self.reference = block["reference"][self.index]
        self.scale = block["scale"][self.index]
        attrs = [graph.nodes[ids[i]] for i in rows]
        self.capacity = np.array([node["kendall_queue"]["capacity_packets"] for node in attrs])
        self.negative = block["reference"][self.rows, VERTEX_METRICS.index("negative_arrival_rate_pps")]
        self.packet_mib = np.divide(self.reference[:, 6], self.reference[:, 3],
                                    out=np.zeros(len(rows)), where=self.reference[:, 3] > 0.)
        self.mean = np.zeros((len(rows), 2))
        self.covariance = np.zeros((len(rows), 2, 2))
        self.observation_covariance = np.zeros((len(rows), len(QUEUE_AXES), len(QUEUE_AXES)))
        self.row_index = {i: row for row, i in enumerate(rows)}
        kinds = np.array([node.get("traffic_kind", "") for node in attrs], dtype=str)
        arrivals, weights = _wire_count_distribution(kinds, self.reference[:, 0], period)
        samples = self._project(arrivals, self.reference[:, 1, None])
        self.bias = np.sum(samples * weights[..., None], axis=1)
        delta = samples - self.bias[:, None, :]
        self.count_covariance = delta.swapaxes(1, 2) @ (delta * weights[..., None])

    def _project(self, arrival, service):
        values = queue_observation(arrival, service, self.negative[:, None],
                                   self.capacity[:, None], self.packet_mib[:, None])
        return (values - self.reference[:, None, :]) / self.scale[:, None, :]

    def _sigma_observations(self, mean, covariance):
        # При Q=0 и точном t0 все пять точек совпадают.
        root = np.zeros_like(covariance)
        active = covariance.any(axis=(1, 2))
        root[active] = np.linalg.cholesky(covariance[active])
        offsets = np.sqrt(2.) * root.swapaxes(1, 2)
        delta = np.concatenate((np.zeros((len(mean), 1, 2)), offsets, -offsets), axis=1)
        rates = self.reference[:, None, :2] + (mean[:, None, :] + delta) * self.scale[:, None, :2]
        # При большом Q точка может дать μ ≤ 0. Для u=μ/μ₀ ниже 1/2
        # продолжаем модель положительной функцией 1/(4(1−u)).
        # Значение и наклон в 1/2 сохраняются, при u=0 получаем μ₀/4.
        nominal = self.reference[:, 1, None]
        u = rates[..., 1] / nominal
        service = np.where(u >= .5, rates[..., 1], nominal / (4. * np.maximum(.5, 1. - u)))
        values = self._project(np.maximum(rates[..., 0], 0.), service)
        return delta, values

    def predict(self, z, process_variance, measurement_variance):
        """Перенос пяти точек Холецкого через h, веса (0, ¼, ¼, ¼, ¼)."""
        prior = self.covariance + np.eye(2) * process_variance
        dx, y = self._sigma_observations(self.mean, prior)
        predicted = y[:, 1:].mean(axis=1)
        dy = y[:, 1:] - predicted[:, None, :]
        cross = dx[:, 1:].swapaxes(1, 2) @ dy / 4.
        innovation_covariance = dy.swapaxes(1, 2) @ dy / 4. + self.count_covariance
        innovation_covariance += np.eye(len(QUEUE_AXES)) * measurement_variance
        return QueuePrediction(z[self.index] - predicted - self.bias,
                               np.linalg.cholesky(innovation_covariance), prior, cross)

    def correct(self, prediction, block, accepted):
        """K = Pxy S⁻¹, P = P⁻ − K S Kᵀ. Решаем с L, не обращая S = LLᵀ."""
        selected = accepted[self.rows]
        if not np.any(selected):
            return
        gain_root = np.linalg.solve(prediction.root, prediction.cross_covariance.swapaxes(1, 2))
        gain_root = gain_root.swapaxes(1, 2)
        residual = prediction.whiten(prediction.innovation)
        x = self.mean + (gain_root @ residual[..., None])[..., 0]
        posterior = prediction.prior - gain_root @ gain_root.swapaxes(1, 2)
        _, y = self._sigma_observations(x, posterior)
        self.mean[selected] = x[selected]
        self.covariance[selected] = posterior[selected]
        index = np.ix_(self.rows[selected], QUEUE_AXES)
        posterior_y = y[selected, 1:]
        block["mean"][index] = posterior_y.mean(axis=1)
        dy = posterior_y - block["mean"][index][:, None, :]
        covariance = dy.swapaxes(1, 2) @ dy / 4.
        self.observation_covariance[selected] = covariance
        block["variance"][index] = covariance.diagonal(axis1=1, axis2=2)
