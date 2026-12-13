"""Project-wide constants for the G-Net baseline model.

This file intentionally contains only static configuration: names, colors,
service templates and topology sizes. Keeping these values in one place makes
it easier to tune the experiment without digging through the builder logic.
"""

# Маршрутизаторы с внешним стыком по схеме сети оператора.
OPERATOR_BORDER_ROUTERS = ("C1", "C5", "C9")
MONITORED_EXTERNAL_PORTS = {"C5": "WAN_C5"}

# Human-readable names of the 9 G-Net layers.
LEVEL_NAMES = {
    "L0": "Сервисы",
    "L1": "Абоненты",
    "L2": "Активное оборудование",
    "L3": "Среда передачи",
    "L4": "Линейные сооружения",
    "L5": "Маршрутизация и срезы",
    "L6": "Питание и запас энергии",
    "L7": "Анализ безопасности",
    "L8": "Пространственное размещение",
}

# Colors are used only by the visualizer. They do not affect calculations.
LEVEL_COLORS = {
    "L0": "#d8f3dc",
    "L1": "#b7e4c7",
    "L2": "#a9def9",
    "L3": "#cdb4db",
    "L4": "#f3c4fb",
    "L5": "#ffc8a2",
    "L6": "#ffd166",
    "L7": "#f4a261",
    "L8": "#d9d9d9",
}

CRITICALITY_COLORS = {
    "gold": "#f4a261",
    "silver": "#8ecae6",
    "bronze": "#90be6d",
}

# Localized names are used only in human-facing reports and visualizations.
# Stable English service identifiers remain unchanged in JSON and code.
SERVICE_DISPLAY_NAMES = {
    "Voice": "Голос",
    "VLC AV": "VLC: голос и видео",
    "FTP": "FTP",
    "DNS": "DNS",
    "Telemost": "Видеоконференция «Телемост»",
    "Live Streaming": "Прямая трансляция",
}

ACTION_DISPLAY_NAMES = {
    "OBSERVE": "продолжить наблюдение",
    "VERIFY_INCIDENT": "перепроверить зарегистрированный инцидент",
    "RECOMMEND_REVIEW": "рассмотреть меры защиты",
    "REVIEW_CONFIRMED_SOURCES": "проверить источник по журналам",
    "REVIEW_TARGET_CAPACITY": "проверить ресурс узла и зависимые потоки",
    "PREPARE_ALTERNATE_ROUTE": "подготовить альтернативный маршрут",
    "PLAN_CHANNEL_CRYPTO": "запланировать установку СКЗИ для защиты канала",
}

RESPONSE_STAGE_DISPLAY_NAMES = {
    "observe": "наблюдать", "confirm_observation": "подтвердить наблюдение",
    "prepare": "подготовить защиту", "protect": "рекомендовать защиту", "emergency": "срочная защита",
}
ATTACK_KIND_DISPLAY_NAMES = {
    "none": "нет угрозы", "dos": "перегрузка одним источником",
    "ddos": "перегрузка несколькими источниками", "syn_flood": "перегрузка незавершёнными соединениями",
    "dns_flood": "перегрузка DNS-запросами", "application_flood": "тяжёлые запросы к медиасерверу",
    "dhcp_flood": "перегрузка службы выдачи адресов DHCP",
    "brute_force": "неудачные попытки входа", "power_attack": "нарушение питания",
    "bgp_hijack": "аномалия происхождения маршрута BGP",
    "privilege_escalation": "повышение привилегий", "network_discovery": "разведка сетевых служб",
    "user_execution": "пользовательский запуск", "exfiltration": "аномальный вынос данных",
    "mobile_network_dos": "нарушение доступности мобильной сети",
    "watch": "наблюдение", "post_incident_residual": "восстановление после события",
    "unknown_degradation_or_attack": "неопределённое ухудшение",
}

# L1 subscriber generation settings.
MOBILE_SUBSCRIBERS_PER_AGG = 80
FIXED_SUBSCRIBERS_PER_AGG = 80
AGGREGATION_MOBILE = ("A1", "A3", "A5")
AGGREGATION_FIXED = ("A2", "A4", "A6")
MOBILE_ACCESS_BY_AGG = {
    "A1": ("RAN1", "RAN2"),
    "A3": ("RAN3", "RAN4"),
    "A5": ("RAN5", "RAN6"),
}
FIXED_ACCESS_BY_AGG = {
    "A2": ("OLT1", "OLT2"),
    "A4": ("OLT3", "OLT4"),
    "A6": ("OLT5", "OLT6"),
}
ACCESS_DEVICE_ROLES = frozenset({"radio-access-node", "optical-line-terminal"})
MOBILE_ACCESS_COUNT = sum(len(nodes) for nodes in MOBILE_ACCESS_BY_AGG.values())
FIXED_ACCESS_COUNT = sum(len(nodes) for nodes in FIXED_ACCESS_BY_AGG.values())
ACCESS_NODE_COUNT = MOBILE_ACCESS_COUNT + FIXED_ACCESS_COUNT
SUBSCRIBER_COUNT = (
    len(AGGREGATION_MOBILE) * MOBILE_SUBSCRIBERS_PER_AGG
    + len(AGGREGATION_FIXED) * FIXED_SUBSCRIBERS_PER_AGG
)

# L2 active equipment: core routers + aggregation + realistic access devices.
AGGREGATION_COUNT = len(AGGREGATION_MOBILE) + len(AGGREGATION_FIXED)
CORE_COUNT = 12
L2_NODE_COUNT = CORE_COUNT + AGGREGATION_COUNT + ACCESS_NODE_COUNT

# Реалистичная плановая нагрузка идеального t0. Значения не подменяют
# фактическую пакетную загрузку, которая отдельно рассчитывается по потокам.
SERVICE_DEMAND_PRESSURE = 0.20
BASELINE_LINK_UTILIZATION = {
    "logical-service-binding": 0.08,
    "fiber": 0.06,
    "ethernet": 0.08,
    "radio": 0.12,
    "radio-backhaul": 0.08,
}

# Monitoring length used for L1 synthetic observations.
L1_MONITORING_SECONDS = 30

# Число обычных измерений для первой оценки дисперсии невязки датчика.
MINIMUM_COVARIANCE_SAMPLES = 4

# Discrete dynamics defaults. DYNAMICS_STEPS is the number of transitions after
# t0; with include_t0=True the exported trajectory has DYNAMICS_STEPS + 1
# snapshots.
DYNAMICS_STEP_SECONDS = 2
DYNAMICS_STEPS = 30
ATTACK_MODE_LABELS = {
    "none": "без атак",
    "sequential": "последовательные атаки",
    "overlap": "атаки с возможным пересечением",
}
INTENSITY_LABELS = {"low": "низкая", "medium": "средняя", "high": "высокая"}


DYNAMICS_CHART_FILES = {
    "overview": "incident_overview.png",
    "koopman": "koopman_consequences.png",
    "arbitrator": "arbitrator_signals.png",
    "timeline": "event_timeline.png",
}

NETWORK_MAP_FILE = "network_topology.png"
DETAILED_MAP_FILES = {
    "levels": "network_levels.png", "addresses": "ip_address_map.png",
    "flows": "service_flow_map.png", "security": "security_dashboard.png",
}
DETAILED_CHART_FILES = {
    "lyapunov": "lyapunov_growth.png", "native_traffic": "native_traffic.png",
    "attack_traffic": "attack_traffic.png", "target_sla": "attacked_node_sla.png",
    "sla": "sla_by_class.png", "capacity": "capacity_bottlenecks.png",
    "service_forecast": "service_sla_forecast.png", "links": "link_utilization.png",
    "resources": "resource_utilization.png",
}


def dynamics_chart_files(dynamics, *, detailed):
    if detailed:
        return DYNAMICS_CHART_FILES | DETAILED_CHART_FILES
    if dynamics.get("config", {}).get("include_packet_simulation") is False:
        return {}
    snapshots = dynamics.get("snapshots", ())
    names = dict(DYNAMICS_CHART_FILES)
    if not any(s.get("incident_forecast", {}).get("status") == "issued" for s in snapshots):
        names.pop("koopman")
    if not any(s.get("attacks", {}).get("events") for s in snapshots):
        names.pop("timeline")
    return names

SLA_COMPLIANCE_METRICS = {
    "gold": "OBS.gold_sla_compliance_ratio",
    "silver": "OBS.silver_delivery_ratio",
    "bronze": "OBS.bronze_delivery_ratio",
}
SLA_PRIORITY_ORDER = tuple(SLA_COMPLIANCE_METRICS)

# Порядок координат блока Купмана, подписи показателей и единицы для проверки прогноза.
CONSEQUENCE_METRICS = {
    "OBS.legitimate_loss_ratio": ("Потери пакетов нормального трафика", "доля"),
    "OBS.legitimate_delivery_ratio": ("Доставка пакетов нормального трафика", "доля"),
    **{metric: (f"Выполнение SLA {grade.title()}", "доля") for grade, metric in SLA_COMPLIANCE_METRICS.items()},
    "OBS.maximum_target_utilization_percent": ("Максимальная загрузка цели", "%"),
    "EDGE.utilization.mean": ("Средняя предложенная нагрузка линий", "доля пропускной способности"),
}
