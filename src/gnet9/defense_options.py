"""Условные варианты для человека. Все оценки заданы для сравнения в модели."""

from __future__ import annotations

from dataclasses import dataclass

import networkx as nx

from .constants import SLA_PRIORITY_ORDER
from .routing import DATA_PLANE_TRANSIT_ROLES, shortest_data_path


@dataclass(frozen=True)
class DefenseOption:
    complexity: int
    effect: float
    capex_items: dict[str, float]
    opex_rate_items: dict[str, float]
    effect_ru: str
    instruction_ru: str
    lead_seconds: float = 0


# Сложность — экспертная шкала 0–100; эффект — доля в сценарии «если согласовано
# и выполнено». Срок до готовности в секундах модели, цены в условных баллах.
OPTIONS = {
    "OBSERVE": DefenseOption(0, 0., {}, {}, "Штатное наблюдение сохраняет исходный риск.",
        "Сверьте показания датчика на следующих шагах."),
    "VERIFY_INCIDENT": DefenseOption(12, .12, {}, {"разбор показаний": .125},
        "Сверка показаний помогает распознать причину.",
        "Сверьте показатели потоков с журналами наблюдаемого узла."),
    "RECOMMEND_REVIEW": DefenseOption(36, .58, {"ёмкость мониторинга": 4.},
        {"анализ журналов": .25, "согласование мер": .15},
        "Проверка услуг и журналов помогает выбрать последующие меры.",
        "Сопоставьте потери и задержки с требованиями услуг и согласуйте меры защиты с дежурным SOC."),
    "REVIEW_CONFIRMED_SOURCES": DefenseOption(55, .76, {"хранение событий": 5., "сопоставление журналов": 3.},
        {"анализ источников": .50, "проверка атрибуции": .25},
        "Данные об источнике позволяют точнее выбрать меры после проверки.",
        "Сопоставьте нагрузку с журналами и подтвердите источник до решения об ограничении доступа."),
    "REVIEW_TARGET_CAPACITY": DefenseOption(42, .82, {"диагностика узла": 4., "хранение замеров": 2.},
        {"проверка ресурсов": .20, "сопоставление с потоками": .10},
        "Проверка узкого места помогает снизить риск для зависимых услуг при устранении причины.",
        "Проверьте ресурс узла и потоки зависимых услуг по указанному нарушению."),
    "PREPARE_ALTERNATE_ROUTE": DefenseOption(72, .93, {"обследование резервного пути": 6., "проект маршрута": 5.},
        {"проверка резерва": .008, "сопровождение плана": .002},
        "После согласования обход может разгрузить целевой узел для потоков с резервным путём.",
        "Подготовьте альтернативный маршрут к тому же серверу. Проверьте запас полосы и SLA на резервном пути.", 600.),
    "PLAN_CHANNEL_CRYPTO": DefenseOption(90, .90, {"средства криптозащиты": 18., "подготовка внедрения": 7.},
        {"сопровождение ключей": .0015, "контроль канала": .0005},
        "После внедрения шифрование снижает риск раскрытия данных в пути. Доступность и корректность BGP оцениваются отдельно.",
        "Запланируйте установку средства криптографической защиты информации (СКЗИ) после проверки защиты обоих концов канала, совместимости и запаса производительности.", 3600.),
}

# Профили сервиса используют обычный RTP, FTP или DNS. Наличие внешнего туннеля
# из названия протокола установить нельзя: это отдельная проверка оператора.
PLAIN_CHANNEL_SERVICES = {"voice", "vlc_av", "ftp", "dns"}


def _flow_key(path, service):
    # Обе ориентации фиксированного пути относятся к одной паре абонент–сервер.
    return (*sorted((path[0], path[-1])), service)


def _plan_evidence(model, objectives, origin_anomalies, breaches):
    """Фиксированные пути из снимка; на цель сохраняем один пример и число защищаемых потоков."""
    alternatives = []
    bypass_cache = {}
    channels = []
    covered = {grade: set() for grade in SLA_PRIORITY_ORDER}
    for objective in objectives:
        target = objective["target_id"]
        if model.graph.nodes[target].get("role") not in DATA_PLANE_TRANSIT_ROLES:
            continue
        alternate, channel = None, None
        node_flows = set()
        dependent_count = sum(row['flow_count'] for row in objective.get('dependencies', []))
        for dependency in objective.get("dependencies", []):
            grade = dependency.get("grade")
            if grade not in covered:
                continue
            for path in dependency.get("routes", []):
                if target not in path[1:-1]:
                    continue
                if target in origin_anomalies and dependency.get("service") in PLAIN_CHANNEL_SERVICES and channel is None:
                    channel = {"target_id": target, "service": dependency["service"], "current_route": path}
                if target not in breaches:
                    continue
                ends = path[0], path[-1]
                if ends not in bypass_cache:
                    try:
                        bypass_cache[ends] = shortest_data_path(model, *ends, excluded_nodes=breaches)
                    except (nx.NetworkXNoPath, nx.NodeNotFound):
                        bypass_cache[ends] = []
                if bypass_cache[ends]:
                    flow = _flow_key(path, dependency["service"])
                    covered[grade].add(flow)
                    node_flows.add(flow)
                    if alternate is None:
                        alternate = {"target_id": target, "current_route": path, "alternative_route": bypass_cache[ends]}
        if alternate:
            alternate.update(covered_flow_count=len(node_flows), dependent_flow_count=dependent_count)
            alternatives.append(alternate)
        if channel:
            channels.append(channel)
    return alternatives, channels, covered


def _affected_flow_counts(objectives, breaches, bypass_flows, horizon):
    # Считаем уникальные нарушенные потоки раздельно в каждый момент. Общий
    # прогноз класса не указывает, через какой узел пойдёт нарушенный поток.
    affected = {"REVIEW_TARGET_CAPACITY": {}, "PREPARE_ALTERNATE_ROUTE": {}}
    for obj in objectives:
        target = obj["target_id"]
        if target not in breaches:
            continue
        for dep in obj.get("dependencies", []):
            grade = dep["grade"]
            if grade not in SLA_PRIORITY_ORDER:
                continue
            for row in dep.get("at_risk_flows", []):
                path, seconds = row["route"], row["horizon_seconds"]
                if target not in path or not 0 <= seconds <= horizon:
                    continue
                flow = _flow_key(path, dep["service"])
                affected["REVIEW_TARGET_CAPACITY"].setdefault((seconds, grade), set()).add(flow)
                if flow in bypass_flows[grade]:
                    affected["PREPARE_ALTERNATE_ROUTE"].setdefault((seconds, grade), set()).add(flow)
    counts = {}
    for action, rows in affected.items():
        by_time = {}
        for (seconds, grade), flows in rows.items():
            by_time.setdefault(seconds, {})[grade] = len(flows)
        counts[action] = by_time
    return counts


def defense_context(model, targets, classifications, objectives, horizon):
    targets = set(targets)
    objectives = [obj for obj in objectives if obj["target_id"] in targets and obj["target_id"] in model.graph]
    breaches = []
    risk_by_node = {}
    for obj in objectives:
        target = obj["target_id"]
        if model.graph.nodes[target].get("level") not in {"L0", "L2"}:
            continue
        cutoff = obj["observation_cutoff_seconds"]
        criteria = []
        failures = []
        for row in obj.get("criteria", []):
            first = row.get("first_forecast_breach_seconds")
            predicted = first is not None and cutoff < first <= cutoff + horizon
            if row.get("compliant") is not None or predicted:
                criteria.append(row)
            if row.get("compliant") is False or predicted:
                failures.append(row)
        if failures:
            risk_by_node[target] = len(failures) / len(criteria)
            breaches.append({"target_id": target, "metrics": [row["metric_id"] for row in failures]})
    rows = [row for row in classifications if row.get("target_id") in targets]
    origins = {row["target_id"] for row in rows if row.get("signals", {}).get("invalid_prefix_origin_count", 0) > 0}
    alternatives, channels, bypass_flows = _plan_evidence(model, objectives, origins, set(risk_by_node))
    coverage = _affected_flow_counts(objectives, risk_by_node, bypass_flows, horizon)
    sources = [{"target_id": row["target_id"]} for row in rows if row.get("kind") in {
        "dos", "ddos", "syn_flood", "dns_flood", "application_flood", "brute_force"}]

    return {
        "REVIEW_CONFIRMED_SOURCES": (sources, "Нужны наблюдения запросов или попыток входа для сверки источника."),
        "REVIEW_TARGET_CAPACITY": (breaches, "Нужно наблюдаемое или прогнозное нарушение целевого показателя ресурса узла."),
        "PREPARE_ALTERNATE_ROUTE": (alternatives, "Нужны нарушение на транзитном узле и физический обход к тому же серверу."),
        "PLAN_CHANNEL_CRYPTO": (channels, "Нужны аномалия происхождения префикса и зависимый путь с открытым протоколом. Проверьте наличие внешнего защищённого туннеля."),
    }, risk_by_node, coverage


def option_estimates(context, horizon, budget):
    records, costs = {}, {}
    for action, option in OPTIONS.items():
        evidence, reason = context.get(action, ([], "Доступно дежурному для проверки наблюдений."))
        applicable = action not in context or bool(evidence)
        available = applicable and horizon >= option.lead_seconds
        capex = sum(option.capex_items.values())
        rate = sum(option.opex_rate_items.values())
        records[action] = {
            "complexity_points": option.complexity, "lead_time_seconds": option.lead_seconds,
            "applicable": applicable, "available_in_horizon": available, "evidence": evidence,
            "applicability_ru": reason, "effect_ru": option.effect_ru, "instruction_ru": option.instruction_ru,
            "assumed_effectiveness": option.effect, "capex_points": capex, "opex_points_per_second": rate,
            "capex_items": dict(option.capex_items), "opex_rate_items": dict(option.opex_rate_items),
        }
        if available:
            total = capex + rate * horizon
            costs[action] = {"capex_items": dict(option.capex_items), "opex_rate_items": dict(option.opex_rate_items),
                             "capex_points": capex, "opex_points_per_second": rate, "horizon_seconds": horizon,
                             "opex_points": rate * horizon, "total_cost_points": total, "normalized_cost": total / budget}
    return records, costs
