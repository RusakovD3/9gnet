"""Перенос измеренного импульса потерь и задержки для медиапотоков."""

from collections import defaultdict
from dataclasses import dataclass
from math import isfinite
from statistics import median


DELAY = "one_way_media_latency_ms"
RATE = "media_bitrate_kbps"
SOURCE = "media_pulse_koopman"
DEPENDENCY_SOURCE = "dependency_koopman"


def pulse_increments(delta, previous):
    """Два остаточных приращения в единицах входа за 2 с.

    Подъём (x, a, b) → (x+a, b, 0) ограничивает рост двумя шагами.
    При первом скачке на 80 мс допускаем ещё два приращения по 40 мс.
    При следующем замере 40 после 80 переносим только 40. Равномерный
    или ослабевающий за пределами этого диапазона рост не экстраполируем.
    """
    if delta <= 0:
        return 0., 0.
    if previous <= 0:
        return delta / 2, delta / 2
    if 1.5 * delta <= previous <= 2.5 * delta:
        return delta, 0.
    return 0., 0.


@dataclass(frozen=True)
class MediaPath:
    first: float
    second: float
    budget: float | None
    peers: int
    demand_margin: float = 0.
    source: str = SOURCE
    inputs: dict | None = None

    def value(self, step):
        # Условное продолжение после фронта при постоянном уровне.
        return self.first if step == 1 else self.second


class MediaPulse:
    """Два соседних изменения. Состояние наблюдения не участвует в обучении."""

    def __init__(self):
        self.previous = {}

    def observe(self, flows, issue):
        groups = defaultdict(dict)
        current = {}
        for flow in flows:
            if flow.get("security_excluded_from_sla_accounting"):
                continue
            metrics = flow.get("slo_evaluation", {}).get("metrics", {})
            rate, delay = metrics.get(RATE, {}), metrics.get(DELAY, {})
            client = flow.get("client_node")
            total = flow.get("packet_count", 0)
            lost = flow.get("observed_dropped_packets", 0)
            offered = flow.get("payload_bytes")
            policy = rate.get("budget_value")
            ms = delay.get("observed_value")
            if (not client or not flow.get("server_node") or not 0 <= lost <= total or total <= 0
                    or flow.get("interval_seconds") != 2 or flow.get("arrival_process") not in
                    ("poisson", "expected_reference") or rate.get("unit") != "kbit/s"
                    or rate.get("comparison") != "gte" or delay.get("unit") != "ms"
                    or delay.get("comparison") != "lte" or not rate.get("required", True)
                    or not delay.get("required", True) or rate.get("compliant") is None
                    or delay.get("compliant") is None or any(v is None or not isfinite(v) or v < 0
                                                            for v in (policy, ms, offered))):
                continue
            service = flow["traffic_kind"]
            group = service, flow.get("server_node"), flow.get("sla_grade"), policy
            key = group, client
            loss = lost / total
            extra = flow.get("transport_queue", {}).get("additional_delay_ms", 0.) or 0.
            if not 0 <= extra <= ms + 1e-4:
                continue
            base = ms - extra
            old = self.previous.get(key)
            dx = base - old[0] if old else None
            dp = loss - old[1] if old else None
            current[key] = base, loss, dx, dp
            if issue and lost and old and old[2] is not None and flow["arrival_process"] == "poisson":
                groups[group][client] = (ms, base, dx, old[2], loss, dp, old[3], offered * .004)
        self.previous = current
        paths = {}
        for (service, server, grade, policy), rows in groups.items():
            n = len(rows)
            if n < 3:
                continue
            _, _, delta, prior, loss, change, past, demand = map(median, zip(*rows.values()))
            # Устойчивый к выбросам масштаб разброса группового спроса, кбит/с.
            # При одинаковом спросе запас равен нулю.
            spread = median(abs(row[-1] - demand) for row in rows.values()) / n**.5
            da, db = pulse_increments(delta, prior)
            pa, pb = pulse_increments(change, past)
            for client, (ms, base, dx, _, _, dp, _, _) in rows.items():
                # Сдвиг задержки подтверждают собственные потери и рост
                # базовой задержки. Порог индивидуален, его берёт вызывающий код.
                if dx > 0 and dp > 0 and da > 0:
                    # Заполнение очереди уже входит в ms. При росте базовой
                    # задержки берём больший из двух вкладов без двойного счёта.
                    paths[service, client, DELAY] = MediaPath(
                        max(ms, base + da), max(ms, base + da + db), None, n)
                if dp > 0 and pa > 0 and demand > 0:
                    paths[service, client, RATE] = MediaPath(
                        demand * max(0., 1 - loss - pa), demand * max(0., 1 - loss - pa - pb),
                        min(policy, demand), n, spread)
        return paths
