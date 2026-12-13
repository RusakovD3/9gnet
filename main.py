"""Запуск модели сети GNet9 и сохранение результатов эксперимента."""

import argparse
import csv
import json
import secrets
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
from tempfile import NamedTemporaryFile
from datetime import datetime
from time import perf_counter
from typing import Any, TextIO

from src.gnet9.attack_signatures import signature_catalog
from src.gnet9.attacks import (
    SCENARIO_INGRESS, SCENARIO_TARGETS, attack_catalog, mitre_tensor_mapping_catalog, validate_scenario_endpoints,
)
from src.gnet9.decision_dialogue import describe_incident_case, export_algorithm_dialogue
from src.gnet9.incident_forecast import issued_incident_cases
from src.gnet9.detection_rules import export_detection_rules
from src.gnet9.constants import (ATTACK_KIND_DISPLAY_NAMES, ATTACK_MODE_LABELS,
                                 INTENSITY_LABELS, NETWORK_MAP_FILE, RESPONSE_STAGE_DISPLAY_NAMES)
from src.gnet9.dynamics import DynamicsConfig, simulate_stationary_dynamics
from src.gnet9.service_catalog import CODEC_CATALOG
from src.gnet9.runtime_metrics import compact_runtime_state
from src.gnet9.run_report import build_run_summary, write_run_summary
from src.gnet9.topology_builder import GNetBaselineBuilder
from src.gnet9.tensor_series import TensorSeries


L1_MONITORING_FIELDS = [
    "subscriber_id",
    "role",
    "home_access",
    "sla_grade",
    "traffic_kind",
    "codec",
    "access_profile",
    "access_capacity_mbps",
    "access_latency_ms",
    "access_architecture_reference_url",
    "second",
    "bitrate_kbps",
    "latency_ms",
    "jitter_ms",
    "packet_loss_percent",
    "queue_depth_packets",
    "utilization_rho",
    "bitrate_slo_ok",
    "latency_slo_ok",
    "loss_slo_ok",
    "jitter_slo_ok",
    "bitrate_drop_alarm",
]


def iter_nodes_by_level(model, level: str):
    """Yield graph nodes for one G-Net level."""
    return (
        (node_id, attrs)
        for node_id, attrs in model.graph.nodes(data=True)
        if attrs.get("level") == level
    )


def iter_l1_subscribers(model):
    return iter_nodes_by_level(model, "L1")


def iter_l2_equipment(model):
    return iter_nodes_by_level(model, "L2")


def export_l2_equipment_profiles(model, path: Path) -> None:
    """Export Cisco L2 profiles, provenance and synthetic baseline telemetry."""
    rows = []
    for node_id, attrs in iter_l2_equipment(model):
        rows.append(
            {
                "node_id": node_id,
                "role": attrs.get("role"),
                "platform_profile": attrs.get("platform_profile"),
                "platform_family": attrs.get("platform_family"),
                "l2_profile": attrs.get("l2_profile"),
                "l2_raw_baseline": attrs.get("l2_raw_baseline"),
                "l2_load_index": attrs.get("l2_load_index"),
                "l2_scale_pressure": attrs.get("l2_scale_pressure"),
                "l2_mgmt_pressure": attrs.get("l2_mgmt_pressure"),
                "l2_thermal_pressure": attrs.get("l2_thermal_pressure"),
                "l2_health_index": attrs.get("l2_health_index"),
                "physical_high_speed_ports_used": attrs.get("physical_high_speed_ports_used"),
                "power_architecture": attrs.get("power_architecture"),
            }
        )
    path.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")


def export_l0_server_service_catalog(model, path: Path) -> None:
    """Экспортировать серверы, размещённые сервисы и базовую телеметрию L0."""
    server_runtime = {
        node_id: {
            "runtime": attrs.get("runtime", {}),
            "power_architecture": attrs.get("power_architecture", {}),
            "physical_links": [
                {
                    "peer": neighbor,
                    "capacity_mbps": model.graph.edges[node_id, neighbor].get("capacity_mbps"),
                    "physical_profile": model.graph.edges[node_id, neighbor].get("physical_profile"),
                }
                for neighbor in model.graph.neighbors(node_id)
                if model.graph.edges[node_id, neighbor].get("consumes_server_nic")
            ],
        }
        for node_id, attrs in model.graph.nodes(data=True)
        if attrs.get("role") == "service-server"
    }
    payload = {
        "servers": [
            {
                **asdict(server),
                **server_runtime.get(server.server_id, {}),
                "standby_services": model.graph.nodes[server.server_id].get("standby_services", []),
            }
            for server in model.servers
        ],
        "services": [
            {
                **asdict(service),
                "primary_server_id": model.graph.nodes[service.service_id].get("primary_server_id"),
                "standby_hosts": model.graph.nodes[service.service_id].get("standby_hosts", []),
                "failover_policy": model.graph.nodes[service.service_id].get("failover_policy"),
            }
            for service in model.services
        ],
        "codec_profiles": [asdict(profile) for profile in CODEC_CATALOG.values()],
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def export_attack_catalog(
    model,
    path: Path,
    predictive_config: DynamicsConfig | None = None,
) -> None:
    """Экспортировать MITRE-профили и рассчитанные приоритеты защиты узлов."""
    critical_nodes = [
        {"node_id": node_id, "role": attrs.get("role"), **attrs.get("critical_protection", {})}
        for node_id, attrs in model.graph.nodes(data=True)
        if attrs.get("critical_protection", {}).get("is_critical")
    ]
    config = predictive_config or DynamicsConfig()
    catalog = attack_catalog(model, config.attack_scenario, config=config)
    payload = {
        "attacks": catalog,
        "scenarios": {config.attack_scenario: catalog},
        "tensor_mappings": mitre_tensor_mapping_catalog(),
        "observation_signature_matrix": signature_catalog(step_seconds=config.step_seconds),
        "config": config.to_dict(),
        "critical_nodes": critical_nodes,
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


@contextmanager
def _staged_export(path: Path, *, newline: str) -> Iterator[TextIO]:
    """Заменить отчёт только после успешной записи и закрытия файла."""
    stream = NamedTemporaryFile(mode="w", encoding="utf-8", newline=newline, dir=path.parent,
                                prefix=".gnet9-", delete=False)
    staged = Path(stream.name)
    try:
        with stream:
            yield stream
        staged.replace(path)
    finally:
        staged.unlink(missing_ok=True)


def export_l1_monitoring(model, path: Path) -> None:
    """Export full second-by-second L1 monitoring history to CSV."""
    with _staged_export(path, newline="") as file:
        writer = csv.DictWriter(file, fieldnames=L1_MONITORING_FIELDS)
        writer.writeheader()
        for node_id, attrs in iter_l1_subscribers(model):
            base = _l1_export_base(node_id, attrs)
            writer.writerows({**base, **point} for point in attrs.get("monitoring", []))


def export_l1_profiles(model, path: Path) -> None:
    """Export compact L1 subscriber profiles to JSON."""
    profile_keys = [
        "target_bitrate_kbps",
        "min_bitrate_kbps",
        "latency_budget_ms",
        "d0sl_policy",
        "kendall_queue",
    ]
    profiles = []
    for node_id, attrs in iter_l1_subscribers(model):
        profile = _l1_export_base(node_id, attrs)
        profile.update({key: attrs.get(key) for key in profile_keys})
        profiles.append(profile)
    path.write_text(json.dumps(profiles, ensure_ascii=False, indent=2), encoding="utf-8")


def export_parsed_d0sl_catalog(model, path: Path) -> None:
    """Export unique d0sl policies that were actually used by L1 nodes."""
    unique_policies = {}
    for _, attrs in iter_l1_subscribers(model):
        policy = attrs.get("d0sl_policy")
        if policy:
            unique_policies[policy["name"]] = policy

    path.write_text(json.dumps(list(unique_policies.values()), ensure_ascii=False, indent=2), encoding="utf-8")


def _dynamics_export_view(
    dynamics: dict[str, Any], packet_detail: str, *, include_charts: bool = True,
) -> dict[str, Any]:
    """Build a shallow, non-mutating view with the requested packet detail.

    The visualizers need flow records in memory, but writing all detailed
    flow dictionaries for every step makes a normal 60-step export unnecessarily
    large.  Only snapshot/traffic containers are copied; the immutable aggregate
    values are shared until the view is serialized.
    """
    if packet_detail not in {"summary", "flows", "sample"}:
        raise ValueError("packet_detail must be one of: summary, flows, sample")

    runtime_detail = str(dynamics.get("config", {}).get("packet_detail", packet_detail))
    exported = dict(dynamics)
    exported["config"] = {
        **dict(dynamics.get("config", {})),
        "packet_detail": packet_detail,
        "runtime_packet_detail": runtime_detail,
    }
    exported["export_metadata"] = {
        "schema_version": 3,
        "time_unit": "s",
        "forecast_semantics": "conditional_consequences_after_detection",
        "missing_value_semantics": "null_is_not_observed_not_success",
        "packet_detail": packet_detail,
        "metric_axes": "names_and_units_in_traffic.network_state",
        "reference_semantics": "immutable_loaded_healthy_t0",
    }
    exported_snapshots: list[dict[str, Any]] = []
    for source_snapshot in dynamics.get("snapshots", []):
        snapshot = dict(source_snapshot)
        source_traffic = source_snapshot.get("traffic")
        if isinstance(source_traffic, dict):
            traffic = dict(source_traffic)
            if packet_detail == "summary":
                traffic.pop("flows", None)
                traffic.pop("packet_sample", None)
                if isinstance(traffic.get("network_state"), dict):
                    traffic["network_state"] = compact_runtime_state(traffic["network_state"])
            elif packet_detail == "flows":
                traffic.pop("packet_sample", None)
            snapshot["traffic"] = traffic
        exported_snapshots.append(snapshot)
    exported["snapshots"] = exported_snapshots
    return {"export_metadata": exported.pop("export_metadata"),
            "result_summary": build_run_summary(dynamics, include_charts=include_charts, detailed_output=True), **exported}


def _write_dynamics_json(path: Path, payload: dict[str, Any]) -> None:
    """Записывать снимки по одному, заменяя прежний отчёт целиком."""
    encoder = json.JSONEncoder(ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    with _staged_export(path, newline="\n") as stream:
        stream.write("{\n")
        for index, (name, value) in enumerate(payload.items()):
            if index:
                stream.write(",\n")
            stream.write(f"  {encoder.encode(name)}: ")
            if name == "snapshots":
                stream.write("[\n")
                for step, snapshot in enumerate(value):
                    if step:
                        stream.write(",\n")
                    stream.write(f"    {encoder.encode(snapshot)}")
                stream.write("\n  ]")
            else:
                stream.write(encoder.encode(value))
        stream.write("\n}\n")


def export_stationary_dynamics(
    model,
    path: Path,
    config: DynamicsConfig | None = None,
    *,
    packet_detail: str | None = None,
    include_charts: bool = True,
    detailed_output: bool = True,
    compact_traffic_history: bool = False,
) -> dict[str, Any]:
    """Keep the flow history required by the requested export and its visualizations."""
    compact_summary = packet_detail == "summary" and (
        not include_charts or (compact_traffic_history and not detailed_output)
    )
    dynamics = simulate_stationary_dynamics(
        model, config, compact_traffic_history=compact_summary,
    )
    export_detail = packet_detail or str(dynamics.get("config", {}).get("packet_detail", "sample"))
    if detailed_output:
        export_view = _dynamics_export_view(dynamics, export_detail, include_charts=include_charts)
        _write_dynamics_json(path, export_view)
        summary = export_view["result_summary"]
        export_algorithm_dialogue(dynamics, path.with_name("algorithm_dialogue.json"),
                                  path.with_name("algorithm_dialogue.md"))
    else:
        summary = build_run_summary(dynamics, include_charts=include_charts)
    _write_reports(model, dynamics, summary, path.parent)
    return dynamics


def _write_reports(model, dynamics, summary, directory):
    rules = export_detection_rules(model, dynamics["snapshots"], directory / "detection_rules")
    export_step_log(dynamics, directory / "step_log.csv")
    write_run_summary(summary, directory)
    return rules


def export_step_log(dynamics: dict[str, Any], path: Path) -> None:
    """Записать короткий журнал с одной строкой на шаг."""
    columns = ["шаг", "время_с", "фаза", "обучающих_переходов", "модель_обновлена", "Хаусдорф", "состояние_прогноза", "спектральный_радиус", "коэффициент_Ляпунова", "рост_Ляпунова_в_секунду", "тип_угрозы", "решение", "причина", "обычный_трафик_пакетов_с", "атаки_пакетов_с", "отклонение_до_фильтра", "отклонение_после_фильтра", "соблюдение_SLA",
        "фильтр_применён", "переход_принят_в_обучение", "шаг_сигнала", "шаг_выпуска", "новые_цели_сигнала",
        "горизонт_последствий_с", "ожидаемые_потери_в_конце_горизонта_доля",
        "SLA_gold", "SLA_silver", "SLA_bronze", "события_сценария", "цели_сценария",
        "рекомендации_человеку", "семейство_и_механизм_событий", "доля_доставленных_обычных_пакетов",
        "выпуски_по_инцидентам", "новые_инциденты", "наблюдаемые_ID", "ID_выпусков",
        "уточнения_техник", "окно_отсчётов", "запас_до_нарушения", "узел_границы", "показатель_границы",
        "значение", "порог", "единица"]
    sla_by_step = {point["step_index"]: point["score"]
                   for point in dynamics.get("sla_resilience", {}).get("points", [])}
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(columns)
        for snapshot in dynamics["snapshots"]:
            training = snapshot["training"]
            card = snapshot["arbitrator"]["trigger_card"]
            koopman = snapshot["koopman"]
            incident = snapshot.get("incident_forecast", {})
            last = max(incident.get("horizons", ()), key=lambda p: p["horizon_seconds"], default={})
            traffic_summary = snapshot.get("traffic", {}).get("summary", {})
            kalman = koopman.get("kalman_filter", {})
            raw = kalman.get("raw_normalized_vector", [])
            filtered = kalman.get("filtered_normalized_vector", [])
            sla = sla_by_step.get(snapshot["step_index"], "")
            attacks = snapshot.get("attacks", {})
            grades = {tier.get("sla_grade"): tier for tier in attacks.get("sla_restoration", {}).get("tiers", [])}
            sla_values = []
            for grade in ("gold", "silver", "bronze"):
                tier = grades.get(grade, {})
                count = tier.get("flow_count", 0)
                compliant = tier.get("sla_compliant_flow_count")
                sla_values.append(compliant / count if count and compliant is not None else "")
            boundary = snapshot.get("failure_distance", {})
            kind_label = {"pending": "сигнал, ожидается выпуск", "active": "наблюдение продолжается"}.get(
                incident.get("status"))
            if not kind_label:
                kind_label = "; ".join(ATTACK_KIND_DISPLAY_NAMES.get(kind, "неопределённая угроза")
                                       for kind in card["attack_kind"].split("+"))
            def yes_no(value):
                return "да" if value is True else "нет" if value is False else ""
            writer.writerow([
                snapshot["step_index"], snapshot["time_seconds"], ("эталон" if snapshot["step_index"] == 0 else "обучение на исправной паре"
                 if koopman.get("nominal_training", {}).get("transition_accepted") else "наблюдение"),
                training["nominal_transitions"], "да" if training["operator_updated"] else "нет",
                card["signals"]["hausdorff"]["value"], incident.get("status", ""),
                incident.get("spectrum", {}).get("spectral_radius"), incident.get("lyapunov_stability_factor"),
                koopman["lyapunov_derivative_per_second"], kind_label,
                RESPONSE_STAGE_DISPLAY_NAMES[card["response_stage"]], card["reason_ru"],
                traffic_summary.get("normal_arrival_rate_pps", ""), traffic_summary.get("attack_arrival_rate_pps", ""),
                (sum(v*v for v in raw) / len(raw)) ** 0.5 if raw else "",
                (sum(v*v for v in filtered) / len(filtered)) ** 0.5 if filtered else "", sla,
                yes_no(kalman.get("applied_to_nominal_observation")),
                yes_no(koopman.get("nominal_training", {}).get("transition_accepted")),
                incident.get("detected_step"), incident.get("issued_step"), ", ".join(incident.get("pending_target_ids", [])),
                last.get("horizon_seconds"), last.get("metrics", {}).get("OBS.legitimate_loss_ratio"),
                *sla_values,
                "; ".join(str(e.get("attack_id", "")) for e in attacks.get("events", [])),
                "; ".join(sorted({str(e["target_id"]) for e in attacks.get("events", []) if e.get("target_id")})),
                "; ".join(snapshot["arbitrator"]["recommendation"]["steps_ru"]),
                "; ".join(e["attack_label_ru"] for e in attacks.get("events", []) if e.get("attack_label_ru")),
                attacks.get("legitimate_delivery_ratio", ""),
                json.dumps([describe_incident_case(case) for case in issued_incident_cases(snapshot)], ensure_ascii=False),
                json.dumps(incident.get("pending_cases", []), ensure_ascii=False),
                ", ".join(incident.get("active_case_ids", [])),
                ", ".join(c["incident_id"] for c in incident.get("cases", [])),
                ", ".join(f"{r['incident_id']} {c.get('technique_id') or 'не определена'}"
                          for r in incident.get("classification_updates", ())
                          for c in r["interpretation"]["classifications"]),
                incident.get("window", {}).get("requested"),
                *(boundary.get(k) for k in ("distance", "node_id", "metric_id", "value", "limit", "unit")),
            ])


def _l1_export_base(node_id: str, attrs: dict[str, Any]) -> dict[str, Any]:
    """Common L1 fields used by both profile and monitoring exports."""
    return {
        "subscriber_id": node_id,
        "role": attrs.get("role"),
        "home_access": attrs.get("home_access"),
        "sla_grade": attrs.get("sla_grade"),
        "traffic_kind": attrs.get("traffic_kind"),
        "codec": attrs.get("codec"),
        "access_profile": attrs.get("access_profile"),
        "access_capacity_mbps": attrs.get("access_capacity_mbps"),
        "access_latency_ms": attrs.get("access_latency_ms"),
        "access_architecture_reference_url": attrs.get(
            "access_architecture_reference_url"
        ),
    }


def _run_seed(value: str) -> int:
    if value == "random":
        return secrets.randbits(32)
    try:
        return int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Укажите целое число или random.") from exc


def _number_prompt(label, default, minimum, maximum=None):
    while True:
        try:
            number = int(input(f"{label} [{default}] > ").strip() or default)
            if number >= minimum and (maximum is None or number <= maximum):
                return number
        except ValueError:
            pass
        print(f"Введите целое число от {minimum}" + (f" до {maximum}." if maximum is not None else "."))


def _menu(args):
    print("GNet9 · Enter оставляет значение в скобках. Расчёт выполняется в памяти.")
    mode = _number_prompt("1 Норма · 2 Демонстрация · 3 По очереди · 4 С пересечениями · 5 Источник и цель", 2, 1, 5)
    args.attacks = ("none", "overlap", "sequential", "overlap", "sequential")[mode - 1]
    if mode == 5:
        origin = _number_prompt("Источник · 1 Абонент · 2 Внешний вход · 3 Сам маршрутизатор C5", 1, 1, 3)
        target = _number_prompt("Цель · 1 Абонент · 2 Маршрутизатор · 3 Сервер", 3, 1, 3)
        args.attack_origin = ("subscriber", "external", "router_local")[origin - 1]
        args.attack_target = ("subscriber", "router", "server")[target - 1]
    args.intensity = "high" if mode == 2 else "medium"
    if mode >= 3:
        level = _number_prompt("Интенсивность · 1 Низкая · 2 Средняя · 3 Высокая", 3, 1, 3)
        args.intensity = ("low", "medium", "high")[level - 1]
    args.steps = _number_prompt("Число шагов после эталона", 30 if mode == 1 else 60, 2)
    args.step_seconds = _number_prompt("Секунд на шаг", 2, 1, 10)
    args.seed = _number_prompt("Начальное число для повтора", 44 if mode == 2 else 42, 0)
    args.show_flows = bool(_number_prompt("Карта после расчёта · 1 Открыть · 0 Только отчёт", 1, 0, 1))
    args.new_run = True


def _repeat_command(args):
    command = (f"python main.py --steps {args.steps} --step-seconds {args.step_seconds} "
               f"--attacks {args.attacks} --intensity {args.intensity} --seed {args.seed}")
    if args.seed != args.attack_seed:
        command += f" --attack-seed {args.attack_seed}"
    if args.attack_origin:
        command += f" --attack-origin {args.attack_origin} --attack-target {args.attack_target}"
    for flag in ("map", "tensor", "new_run"):
        if (args.show_flows if flag == "map" else getattr(args, flag, False)):
            command += " --" + flag.replace("_", "-")
    return command


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    defaults = DynamicsConfig()
    parser = argparse.ArgumentParser(
        description="Смоделировать сеть GNet9 и сохранить карты, графики и журналы в output/.",
        allow_abbrev=False,
    )
    parser.add_argument("--steps", type=int, metavar="N",
                        help=f"Число шагов после исходного состояния t0, от 2 (по умолчанию {defaults.step_count}).")
    parser.add_argument("--step-seconds", type=int, default=defaults.step_seconds, metavar="S",
                        help=f"Длительность шага от 1 до 10 целых секунд (по умолчанию {defaults.step_seconds}).")
    parser.add_argument("--attacks", choices=ATTACK_MODE_LABELS,
                        help="none — без атак (по умолчанию), sequential — по очереди, overlap — могут пересекаться.")
    parser.add_argument("--attack-origin", choices=SCENARIO_INGRESS,
                        help="Источник модельной нагрузки — абонент, внешний узел или сам пограничный маршрутизатор.")
    parser.add_argument("--attack-target", choices=SCENARIO_TARGETS,
                        help="Цель воздействия: абонент, маршрутизатор или сервер. Укажите вместе с --attack-origin.")
    parser.add_argument("--intensity", choices=INTENSITY_LABELS,
                        help="Частота и сила атак: low — низкая, medium — средняя (по умолчанию), high — высокая.")
    parser.add_argument("--show-flows", action="store_true",
                        help="Открыть пошаговую карту трафика. По умолчанию для показа: 60 шагов, overlap, high.")
    parser.add_argument("--seed", type=_run_seed, default=defaults.normal_traffic_seed, metavar="N|random",
                        help="Начальное число для нормального трафика и сценария атак. По умолчанию 42. "
                             "Значение random выбирает новое число и выводит его для повтора.")
    parser.add_argument("--attack-seed", type=int, metavar="N",
                        help="Задать отдельное начальное число только для сценария атак.")
    for flag, help_text in (
        ("--menu", "Пошаговый выбор опыта и отдельная папка каждого запуска."),
        ("--map", "Открыть карту после расчёта с выбранными параметрами опыта."),
        ("--new-run", "Записать результат в новую папку внутри outputs/."),
        ("--tensor", "Сохранить разреженный тензор пяти измерений в tensor.npz и проверить чтение."),
    ):
        parser.add_argument(flag, action="store_true", default=argparse.SUPPRESS, help=help_text)
    argv = sys.argv[1:] if argv is None else argv
    args = parser.parse_args(argv)
    if getattr(args, "menu", False):
        if set(argv) - {"--menu", "--new-run", "--tensor"}:
            parser.error("В режиме --menu параметры опыта выбираются через меню. Допустимы --tensor и --new-run.")
        try:
            _menu(args)
        except (EOFError, KeyboardInterrupt):
            parser.exit(0, "Расчёт отменён.\n")
    if args.attack_seed is None:
        args.attack_seed = args.seed
    if args.steps is None:
        args.steps = 60 if args.show_flows else defaults.step_count
    if args.attacks is None:
        if args.attack_origin:
            args.attacks = "sequential"
        else:
            args.attacks = "overlap" if args.show_flows else defaults.attack_scenario
    try:
        validate_scenario_endpoints(args.attacks, args.attack_origin, args.attack_target)
    except ValueError as exc:
        parser.error(str(exc))
    if args.intensity is None:
        args.intensity = "high" if args.show_flows else defaults.attack_intensity
    if args.steps < 2:
        parser.error("--steps должно быть целым числом не меньше 2")
    if not 1 <= args.step_seconds <= 10:
        parser.error("--step-seconds должно быть целым числом от 1 до 10")
    if getattr(args, "map", False):
        args.show_flows = True
    return args


def _export_charts(model, dynamics, output_dir: Path, records: list[dict]) -> dict[str, Path]:
    from src.gnet9.dynamics_charts import export_dynamics_charts
    from src.gnet9.visualizer import GNetVisualizer

    directory = output_dir / "charts"
    charts = export_dynamics_charts(dynamics, directory, forecast_records=records)
    diagrams = GNetVisualizer(model)
    charts["network"] = directory / NETWORK_MAP_FILE
    first_forecast = next((s["incident_forecast"] for s in dynamics["snapshots"]
                           if s.get("incident_forecast", {}).get("status") == "issued"), None)
    diagrams.draw_network_logic(charts["network"], forecast=first_forecast)
    return charts


def main() -> None:
    args = parse_args()
    project_root = Path(__file__).resolve().parent
    output_dir = project_root / "output"
    if getattr(args, "new_run", False):
        output_dir = project_root / "outputs" / (datetime.now().strftime("%Y%m%d-%H%M%S-%f") + f"-{args.seed}")
    output_dir.mkdir(parents=True, exist_ok=not getattr(args, "new_run", False))
    started = perf_counter()
    print(f"Продолжительность опыта — {args.step_seconds * args.steps} с. Результаты — {output_dir}")
    print(f"Повторить опыт — {_repeat_command(args)}")
    mode = ATTACK_MODE_LABELS[args.attacks]
    if args.attacks != "none":
        mode += f", интенсивность — {INTENSITY_LABELS[args.intensity]}"
    print(f"Расчёт сети · {mode} · число шагов — {args.steps}, длительность шага — {args.step_seconds} с.", flush=True)
    print(f"Начальные числа · трафик {args.seed} · сценарий {args.attack_seed}.", flush=True)
    config = DynamicsConfig(
        step_count=args.steps, step_seconds=args.step_seconds,
        attack_scenario=args.attacks, attack_intensity=args.intensity,
        attack_origin=args.attack_origin, attack_target=args.attack_target,
        normal_traffic_seed=args.seed, attack_seed=args.attack_seed,
        snapshot_detail="summary", packet_detail="flows" if args.show_flows else "summary",
    )
    model = GNetBaselineBuilder(d0sl_policy_path=project_root / "policies" / "l1_policies.d0sl").build()
    recorder = TensorSeries(model) if getattr(args, "tensor", False) else None
    dynamics = simulate_stationary_dynamics(model, config, compact_traffic_history=not args.show_flows,
                                            tensor_recorder=recorder,
                                            detailed_flow_analysis=False)
    summary = build_run_summary(dynamics)
    if recorder is not None:
        summary["files"]["tensor"] = "tensor.npz"
        summary["tensor"] = recorder.save(output_dir / "tensor.npz")
        print(f"Тензор проверен. Число снимков — {len(recorder.times)}. Файл — {output_dir / 'tensor.npz'}")
    rules_by_incident = _write_reports(model, dynamics, summary, output_dir)
    print("Сохраняю графики и карту сети…", flush=True)
    charts = _export_charts(model, dynamics, output_dir, summary["consequence_forecast"]["records"])
    for name in ("network_dynamics.json", "algorithm_dialogue.json", "algorithm_dialogue.md"):
        (output_dir / name).unlink(missing_ok=True)
    print(f"Для обучения принято исправных переходов — {dynamics['training_summary']['nominal_transitions']}.")
    prediction = summary["consequence_forecast"]
    pending = len(prediction["pending_cases_at_end"])
    print(f"Сигналов — {pending + prediction['issued_count']}. Прогнозов — {prediction['issued_count']}. "
          f"Ожидают следующего шага — {pending}.")
    horizons = sorted(prediction["by_horizon_seconds"], key=float)
    for h in dict.fromkeys(horizons[:1] + horizons[-1:]):
        gold = prediction["by_horizon_seconds"][h]["metrics"].get("OBS.gold_sla_compliance_ratio", {})
        if gold.get("count"):
            print(f"Gold через {h} с · средняя ошибка {100*gold['mae']:.2f} п. п., "
                  f"перенос последнего замера {100*gold['persistence_mae']:.2f} п. п. ({gold['count']} пар).")
    print(f"Расчёт и запись заняли {perf_counter() - started:.2f} с.")
    print(f"Отчёт — {output_dir / 'run_summary.md'}")
    print(f"Журнал — {output_dir / 'step_log.csv'}")
    print(f"План действий оператора — {output_dir / 'detection_rules' / 'soc_playbook.md'}")
    print(f"Графики и карты ({len(charts)}) — {output_dir / 'charts'}")
    if args.show_flows:
        from src.gnet9.flow_visualizer import show_service_flow_window

        show_service_flow_window(model, dynamics["snapshots"], rules_by_incident=rules_by_incident)


if __name__ == "__main__":
    main()
