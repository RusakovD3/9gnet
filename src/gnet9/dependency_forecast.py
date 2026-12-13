"""Перенос измеренного давления по фиксированным зависимостям услуги L0–L8."""

from collections import defaultdict
from dataclasses import dataclass
from math import expm1, isfinite
from statistics import median

from .flow_pulse import DELAY, RATE, DEPENDENCY_SOURCE, MediaPath
from .route_stress import OPERATOR_PERIOD, _next_step_warning
from .service_forecast import _identity
from .sla_flow_projection import DNS_TIMEOUT_RISK_LIMIT

DNS = "dns_timeout_ratio_percent"
RTT = "dns_response_rtt_ms"
QUERY = "dns_query_pressure_ratio"
ACCELERATION = "traffic_acceleration_ratio"
RULE_VERSION = 6


def pressure_path(p0, p1, p2, s0, s1, s2):
    """Доли потерь p и давления s за три соседних отсчёта по 2 с, каждая в [0,1].

    Первый фронт переносим пропорционально датчику. Остаток роста
    считаем началом второго импульса с двумя половинными шагами.
    При p=(0,.10,.21), s=(0,.4,.6) остаток равен .06. Подъём
    (p,a,b) → (p+a,b,0) даёт .29 и .32, затем уровень постоянен.
    """
    if not (0 <= p0 < p1 < p2 <= 1 and 0 <= s0 < s1 < s2 <= 1):
        return None
    ratio = (s2 - s1) / (s1 - s0)
    if not .4 <= ratio <= 2 / 3:
        return None
    primary = (p1 - p0) * ratio
    excess = max(0., p2 - p1 - primary)
    a = primary * min(1., (1. - s2) / (s2 - s1)) + excess / 2
    return min(1., p2 + a), min(1., p2 + a + excess / 2)


def _value(attrs, tensor, name):
    block = attrs.get(tensor)
    if block is None or name not in block.metric_names:
        return None
    x = float(block.data[block.metric_names.index(name)])
    return x if isfinite(x) else None


@dataclass(frozen=True)
class Branch:
    route: tuple
    service: str
    server: str
    zone: str
    site: tuple
    feeder: tuple
    capacities: tuple
    kind: str
    grade: str
    demand: float
    reference_ms: float | None


def _branch(graph, flow, service):
    """Сверяем назначение L0–L1 и путь L2–L5 по t0. Ничего не меняем в графе."""
    client = flow.get("client_node")
    route = tuple(flow.get("route") or ())
    if (not service or client not in graph or len(route) < 4 or any(n not in graph for n in route)
            or service.server_id != flow.get("server_node")
            or graph.nodes[client].get("codec_profile_id") != service.codec_profile_id):
        return None
    path = route if route[0] == client else route[::-1]
    if (path[0] != client or path[-1] != service.server_id
            or graph.nodes[client].get("home_access") != path[1]):
        return None
    ports = {}
    for node in path[1:-1]:
        attrs = graph.nodes[node]
        if (attrs.get("level") != "L2" or _value(attrs, "l5_tensor", "socket_binding_present") != 1
                or (_value(attrs, "l5_tensor", "routing_mode_code") or 0) <= 0):
            return None
        ports[node] = _value(attrs, "tensor", "port_speed_mbps")
    capacities = []
    for u, v in zip(route, route[1:]):
        edge = graph.get_edge_data(u, v, {})
        speed = _value(edge, "l3_tensor", "line_rate_mbps")
        limits = (speed, ports.get(u, speed), ports.get(v, speed))
        if not all(c and c > 0 for c in limits):
            return None
        capacities.append(((u, v), min(limits)))
    access = graph.nodes[path[1]]
    uplink = graph.get_edge_data(path[1], path[2], {}) or graph.get_edge_data(path[2], path[1], {})
    feeder = tuple(_value(uplink, "l4_tensor", k) for k in ("x_mid", "y_mid", "length_m"))
    site = tuple(_value(access, "l8_tensor", k) for k in ("x", "y"))
    zone = access.get("power_zone")
    if (not zone or None in site + feeder or feeder[-1] <= 0
            or (_value(access, "l6_tensor", "energy_reserve_ratio") or 0) <= 0):
        return None
    demand = (flow.get("dns_queries") if flow.get("traffic_kind") == "dns"
              else (flow.get("payload_bytes") or 0) * .008 / OPERATOR_PERIOD)
    if not demand or not isfinite(demand) or demand <= 0:
        return None
    rtt = flow["slo_evaluation"]["metrics"].get(RTT, {}).get("observed_value")
    return Branch(route, service.service_id, service.server_id, zone, site, feeder, tuple(capacities),
                  flow["traffic_kind"], flow.get("sla_grade"), demand, rtt)


def _support(rows):
    # Отдельный голос требует другой линии (L4), питания (L6) и площадки (L8).
    # Нижняя оценка числа независимых ветвей, одинаковая при перестановке строк.
    zones, sites, feeders = set(), set(), set()
    for b in sorted((b for _, b in rows), key=lambda x: x.route):
        if b.zone not in zones and b.site not in sites and b.feeder not in feeders:
            zones.add(b.zone)
            sites.add(b.site)
            feeders.add(b.feeder)
    return len(zones)


def _measured(flow, criterion, unit, comparison):
    m = flow["slo_evaluation"]["metrics"].get(criterion, {})
    if (m.get("compliant") and m.get("required", True) and m.get("comparison") == comparison
            and m.get("unit") == unit and all(x is not None and isfinite(x) and x >= 0
                                             for x in (m.get("observed_value"), m.get("budget_value"),
                                                       m.get("effective_budget_value", m.get("budget_value"))))):
        return m
    return None


class DependencyForecast:
    """Разреженное вложение поток → ветвь → услуга → поток. Память только на два шага."""

    def __init__(self, model):
        self.graph = model.graph
        self.services = {s.service_id: s for s in model.services}
        arb = self.graph.nodes.get("ARB", {})
        self.confidence = _value(arb, "tensor", "decision_confidence")
        self.paths = {}
        self.history = {}
        self.last = None
        self.blocked = set()
        self.timeouts = {}
        self.residual = {}

    def refine_route(self, warnings):
        """Сохраняем более раннее пересечение. Отдельно проверяем затухание."""
        issued = {_identity(w): w for w in warnings if _identity(w) not in self.blocked}
        for key, w in self.timeouts.items():
            issued.setdefault(key, w)
        return list(issued.values())

    def observe(self, flows, sensors, *, time_seconds, issue_forecast):
        paths = {}
        self.blocked.clear()
        self.timeouts.clear()
        if time_seconds == 0:
            self.paths.clear()
            for f in flows:
                if (f.get("security_excluded_from_sla_accounting") or f.get("arrival_process") != "expected_reference"
                        or f.get("interval_seconds") != OPERATOR_PERIOD or not f.get("slo_evaluation")):
                    continue
                path = _branch(self.graph, f, self.services.get(f.get("service_node")))
                if path:
                    self.paths[f["client_node"]] = path
        if self.last != time_seconds - OPERATOR_PERIOD:
            self.history.clear()
            self.residual.clear()
        self.last = time_seconds
        signals = defaultdict(float)
        for sample in sensors or ():
            for channel in (ACCELERATION, QUERY):
                x = sample.get("signals", {}).get(channel)
                if isinstance(x, (int, float)) and 0 < x <= 1:
                    key = sample.get("sensor_node_id"), channel
                    signals[key] = max(signals[key], x)
        groups = defaultdict(list)
        loads = defaultdict(float)
        if sensors is not None and self.confidence and 0 < self.confidence <= 1:
            for f in flows:
                b = self.paths.get(f.get("client_node"))
                if (not b or f.get("security_excluded_from_sla_accounting")
                        or f.get("interval_seconds") != OPERATOR_PERIOD
                        or f.get("traffic_kind") != b.kind or f.get("sla_grade") != b.grade
                        or f.get("server_node") != b.server or f.get("service_node") != b.service
                        or tuple(f.get("route") or ()) != b.route or not f.get("slo_evaluation")
                        or f.get("arrival_process") not in ("expected_reference", "poisson")
                        or f.get("wire_bytes") is None
                        or not isfinite(f["wire_bytes"]) or f["wire_bytes"] < 0):
                    continue
                # Предложенная нагрузка обычных потоков на одно направление,
                # Мбит/с. 250 000 байт за 2 с дают 1 Мбит/с.
                offered = f["wire_bytes"] * 8 / OPERATOR_PERIOD / 1e6
                for edge, _ in b.capacities:
                    loads[edge] += offered
                if b.kind in ("voice", "vlc_av", "dns"):
                    groups[b.server, b.kind].append((f, b))
        current = {}
        residual = {}
        for key, rows in groups.items():
            server, kind = key
            dns = kind == "dns"
            pressure = signals[server, QUERY if dns else ACCELERATION]
            measured = []
            for f, b in rows:
                if any(loads[edge] > capacity for edge, capacity in b.capacities):
                    continue
                n = f.get("dns_queries" if dns else "packet_count")
                k = f.get("dns_timeout_count" if dns else "observed_dropped_packets")
                if n and k is not None and 0 <= k <= n and isfinite(n):
                    measured.append((f, b))
            branches = _support(measured)
            if branches < 3:
                continue
            by_zone = defaultdict(list)
            for f, b in measured:
                by_zone[b.zone].append((f["dns_timeout_count"] / f["dns_queries"] if dns
                                        else f["observed_dropped_packets"] / f["packet_count"]))
            loss = median(median(v) for v in by_zone.values())
            rho = median(f.get("transport_queue", {}).get("utilization_rho") or 0. for f, b in measured)
            old = self.history.get(key, ())
            current[key] = (*old[-1:], (loss, pressure, rho))
            if len(old) < 2 or not pressure:
                continue
            if dns:
                if issue_forecast:
                    self._dns(measured, old, pressure, time_seconds, paths)
                continue
            branches = _support([(f, b) for f, b in measured if f["observed_dropped_packets"]])
            if branches < 3 or sum(median(v) > 0 for v in by_zone.values()) < self.confidence * len(by_zone):
                continue
            (p0, s0, _), (p1, s1, previous_rho) = old
            path = pressure_path(p0, p1, loss, s0, s1, pressure)
            # У одиночного импульса уже есть оценка по классу. Смена
            # модели требует второй волны выше разрешения счётчика.
            resolution = 1. / median(f["packet_count"] for f, _ in measured)
            if path and p0 <= resolution and 2 * (path[1] - path[0]) <= resolution:
                path = None
            if path and path[1] > path[0]:
                residual[key] = path[1] - path[0]
            elif key in self.residual and s1 < pressure and p1 < loss:
                # После нового наблюдения переносим только неиспользованный
                # остаток. Ограничиваем его фактически измеренным ростом.
                p = min(1., loss + min(loss - p1, self.residual[key]))
                path = p, p
            if issue_forecast:
                cooling = s0 < s1 == pressure and 1 < rho < previous_rho and loss - p1 > resolution
                self._media(measured, path, cooling, loss, branches, paths)
        self.history, self.residual = current, residual
        return paths

    def _media(self, rows, path, cooling, loss, branches, paths):
        if not (path or cooling):
            return
        # Для класса с систематическими локальными потерями сохраняем
        # более узкий прогноз по классу и маршруту.
        offsets = defaultdict(list)
        for f, b in rows:
            offsets[b.grade].append(f["observed_dropped_packets"] - loss * f["packet_count"])
        local = {grade for grade, differences in offsets.items() if median(differences) > 1}
        for f, b in rows:
            key = f["traffic_kind"], f["client_node"]
            if not f["observed_dropped_packets"] or b.grade in local:
                continue
            inputs = {"supporting_domains": branches, "current_loss_fraction": loss}
            if cooling and (f.get("transport_queue", {}).get("utilization_rho") or 0) > 1:
                # Датчик вышел на плато, а очередь разгружается. Для этой
                # ветви уже нет подтверждения дальнейшего роста задержки.
                ms = _measured(f, DELAY, "ms", "lte")
                if ms:
                    value = ms["observed_value"]
                    paths[(*key, DELAY)] = MediaPath(value, value, None, len(rows), source=DEPENDENCY_SOURCE,
                                                     inputs=inputs)
                    self.blocked.add((*key, DELAY))
                path_loss = loss, loss
            elif path:
                # При добавочных потерях конкретного пути не заменяем его
                # лучшим средним по серверу. Один пакет — точность счётчика.
                if f["observed_dropped_packets"] > loss * f["packet_count"] + 1:
                    continue
                path_loss = path
            else:
                continue
            m = _measured(f, RATE, "kbit/s", "gte")
            if m:
                limit = min(b.demand, m["budget_value"])
                first, second = (b.demand * (1 - p) for p in path_loss)
                paths[(*key, RATE)] = MediaPath(first, second, limit, len(rows), source=DEPENDENCY_SOURCE,
                    inputs={**inputs, "reference_kbps": b.demand, "projected_loss_fractions": list(path_loss)})
                if cooling and first >= limit - 1e-6:
                    self.blocked.add((*key, RATE))

    def _dns(self, rows, history, pressure, t, paths):
        (_, s0, _), (_, s1, _) = history
        branches = _support([(f, b) for f, b in rows if f["dns_timeout_count"]])
        if branches < 3:
            return
        if s0 == s1 == pressure:
            self.blocked.update(("dns", f["client_node"], DNS) for f, _ in rows)
        if pressure <= s1:
            return
        fraction = sum(f["dns_timeout_count"] for f, _ in rows) / sum(f["dns_queries"] for f, _ in rows)
        projected_pressure = min(1., pressure + (pressure - s1) * (1 if s1 else .5))
        gain = projected_pressure / pressure
        p = min(1., fraction * gain)
        for f, b in rows:
            key = "dns", f["client_node"]
            ms = _measured(f, RTT, "ms", "lte")
            if ms and b.reference_ms is not None and f["dns_timeout_count"]:
                predicted = b.reference_ms + (ms["observed_value"] - b.reference_ms) * gain
                if predicted > ms.get("effective_budget_value", ms["budget_value"]):
                    paths[(*key, RTT)] = MediaPath(predicted, predicted, None, len(rows), source=DEPENDENCY_SOURCE,
                        inputs={"supporting_domains": branches, "dns_pressure": pressure, "pressure_gain": gain})
            m = _measured(f, DNS, "%", "lte")
            if not m or not s1:
                continue
            limit = m.get("effective_budget_value", m["budget_value"])
            # Вероятность хотя бы одного тайм-аута к шагу j при постоянной
            # доле p: 1-exp(-j·λ·p). При λ=4, p=.12 медиана равна двум шагам.
            risk = -expm1(-b.demand * p)
            if risk < DNS_TIMEOUT_RISK_LIMIT or 100 * p <= limit or 100 / b.demand <= limit:
                continue
            step = 1 if risk >= .5 else 2
            warning = _next_step_warning(f, DNS, m, 100 * p, t, DEPENDENCY_SOURCE, dns_pressure=pressure,
                supporting_domains=branches, reference_queries=b.demand, pressure_gain=gain,
                estimated_probability_at_least_one_timeout=-expm1(-step * b.demand * p))
            warning["horizon_seconds"] = step * OPERATOR_PERIOD
            warning["target_time_seconds"] = t + warning["horizon_seconds"]
            self.timeouts[(*key, DNS)] = warning
