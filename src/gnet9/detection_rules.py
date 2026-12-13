"""Локальный экспорт правил наблюдения из состоявшегося прогона GNet9."""

from ipaddress import ip_address
import json
from pathlib import Path
from uuid import NAMESPACE_OID, uuid5

from .attacks import AttackKind, MITRE_TENSOR_MAPPINGS, USER_EXECUTION_FIXTURE
from .constants import ATTACK_KIND_DISPLAY_NAMES
from .decision_dialogue import describe_defense_cost, format_defense_options
from .incident_forecast import issued_incident_cases
from .target_objectives import format_target_objective
from .source_origin import format_origin


CLASSIFICATION_SOURCE = "incident_sensor_hypothesis"
# Иллюстративный порог локального правила, SYN-пакетов к одному адресу за секунду.
DEMO_SYN_THRESHOLD_PPS = 100


def export_detection_rules(model, snapshots, directory: Path) -> dict[str, list[dict]]:
    directory.mkdir(exist_ok=True)
    mappings = {item.technique_id: item for item in MITRE_TENSOR_MAPPINGS if item.technique_id}
    known_kinds = {kind.value for kind in AttackKind}
    observations = []
    sigma_selectors = set()
    syn_ids = {}
    has_user_execution_fixture = False
    cases = []
    pending = []
    last_fixture_step = {}
    updates = []
    for snapshot in snapshots:
        for update in snapshot.get("incident_forecast", {}).get("classification_updates", ()):
            updates.append({"incident_id": update["incident_id"],
                "step": update["step_index"], "time_seconds": update["time_seconds"],
                "techniques": [r.get("technique_id") for r in update["interpretation"]["classifications"]]})
        step = snapshot.get("step_index")
        for sample in snapshot.get("attacks", {}).get("endpoint_file_observations", ()):
            if step is not None and sample.get("sample_text") == USER_EXECUTION_FIXTURE:
                last_fixture_step[sample["sensor_node_id"]] = step
        pending = snapshot.get("incident_forecast", {}).get("pending_cases", [])
        for incident in issued_incident_cases(snapshot):
            position = {k: incident.get(k) for k in ("incident_id", "detected_step", "detected_time_seconds",
                                                       "issued_step", "issued_time_seconds")}
            interpretation = incident.get("interpretation", {})
            recommendation = incident.get("recommendation", {})
            rules = []
            cases.append({**position, "target_ids": incident["target_ids"],
                          "sla_observation": recommendation.get("sla_observation", {}),
                          "primary_action_ru": recommendation.get("primary_action_ru"),
                          "steps_ru": recommendation.get("steps_ru", []), "rules": rules,
                          "expected_consequences": incident["horizons"],
                          "metric_scope": incident.get("metric_scope"),
                          "target_objectives": incident.get("target_objectives", []),
                          "ambiguous_observation": incident.get("ambiguous_observation", False),
                          "forcing_assumption": incident.get("forcing_assumption"),
                          "target_utilization_ids": incident.get("target_utilization_ids"),
                          "target_load_assumption": incident.get("target_load_assumption"),
                          "target_load_ranges_percent": incident.get("target_load_ranges_percent"),
                          "probability_is_calibrated": interpretation.get("probability_is_calibrated", False),
                          "recommended_action": recommendation.get("action"),
                          "classifications": interpretation.get("classifications", []),
                          "kill_chain": interpretation.get("kill_chain", []),
                          "game_theory": incident.get("game_theory", {}),
                          "source_confirmation_required": recommendation.get("source_confirmation_required"),
                          "response_stage": recommendation.get("response_stage"),
                          "source_confirmed": incident.get("source_confirmed", False)})
            for row in interpretation.get("classifications", []):
                target = row["target_id"]
                kind = row.get("kind")
                technique = row.get("technique_id")
                observations.append({**position, "classification_source": CLASSIFICATION_SOURCE,
                                     "origin_hypothesis": row.get("origin_hypothesis"),
                                     "ambiguous_observation": incident.get("ambiguous_observation", False),
                                     "target_id": target, "level": row.get("level"), "attack_kind": kind,
                                     "technique_id": technique, "technique_probabilities": row.get("technique_probabilities", {})})
                if technique in mappings:
                    selector = ("technique_id", technique)
                elif kind in known_kinds:
                    selector = ("attack_kind", kind)
                else:
                    selector = None
                if selector:
                    sigma_selectors.add(selector)
                    rules.append({"format": "Sigma", "file": "gnet9.yml", "id": _sigma_id(*selector),
                                  "target_id": target})
                fixture_step = last_fixture_step.get(target)
                if (kind == AttackKind.USER_EXECUTION.value and technique == "T1204" and fixture_step is not None
                        and fixture_step in (position["detected_step"], position["issued_step"])):
                    has_user_execution_fixture = True
                    rules.append({"format": "YARA", "file": "gnet9.yar", "id": "gnet9_synthetic_user_execution",
                                  "sample": "user_execution_fixture.txt", "sample_step": fixture_step, "target_id": target})
                if kind == AttackKind.SYN_FLOOD.value and technique == "T1499.001" and model is not None:
                    address = model.graph.nodes[target].get("ip_address") if target in model.graph else None
                    if address:
                        destination = str(ip_address(address))
                        sid = syn_ids.setdefault(destination, 9_000_001 + len(syn_ids))
                        rules.append({"format": "Suricata", "file": "gnet9.rules", "sid": sid, "target_id": target})

    playbook = {"schema_version": 2, "mode": "human_review",
                "reading_guide_ru": "План для оператора — soc_playbook.md. Найдите эпизод по incident_id. "
                                   "steps_ru перечисляет действия, rules — связанные правила. "
                                   "expected_consequences содержит прогноз на момент его выдачи.",
                "incidents": cases, "classification_updates": updates,
                "pending_cases_at_end": pending}
    (directory / "soc_playbook.json").write_text(json.dumps(playbook, ensure_ascii=False, indent=2,
                                                           allow_nan=False) + "\n", encoding="utf-8")
    sigma = "\n---\n".join(
        _sigma_rule(field, value, mappings[value].mitre_url if field == "technique_id" else None)
        for field, value in sorted(sigma_selectors)
    )
    suricata = "".join(
        _suricata_syn_rule(destination, DEMO_SYN_THRESHOLD_PPS, sid=sid) for destination, sid in syn_ids.items()
    )
    _write_optional(directory / "gnet9.yml", sigma)
    _write_optional(directory / "gnet9.rules", suricata)
    _write_optional(
        directory / "observations.jsonl",
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in observations),
    )
    yara_file = directory / "gnet9.yar"
    yara_sample = directory / "user_execution_fixture.txt"
    _write_optional(yara_file, _user_execution_yara_rule() if has_user_execution_fixture else "")
    _write_optional(yara_sample, USER_EXECUTION_FIXTURE if has_user_execution_fixture else "")
    manifest = {
        "scope": "simulation_review_only",
        "playbook": {"file": "soc_playbook.json", "incident_count": len(cases)},
        "sigma": {
            "rule_count": len(sigma_selectors), "file": "gnet9.yml" if sigma else None,
            "input": "observations.jsonl" if observations else None,
            "semantics": "matches_gnet9_observed_hypotheses",
            "required_fields": ["classification_source", *sorted({field for field, _ in sigma_selectors})],
            "observed_classification_sources": [CLASSIFICATION_SOURCE],
        },
        "suricata": {
            "rule_count": len(syn_ids), "file": "gnet9.rules" if suricata else None,
            "semantics": "alert_only_demo_threshold_at_observed_target",
            "threshold_basis": "illustrative_setting_not_measured_syn_rate",
            "syn_rate_thresholds_packets_per_second": dict.fromkeys(syn_ids, DEMO_SYN_THRESHOLD_PPS),
        },
        "yara": {
            "rule_count": int(has_user_execution_fixture),
            "file": yara_file.name if has_user_execution_fixture else None,
            "sample": yara_sample.name if has_user_execution_fixture else None,
            "semantics": "benign_simulator_fixture_only",
            "reason": None if has_user_execution_fixture else "no_synthetic_user_execution_fixture",
        },
    }
    (directory / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    (directory / "soc_playbook.md").write_text(_operator_playbook(cases, pending, updates), encoding="utf-8")
    return {case["incident_id"]: case["rules"] for case in cases}


def _operator_playbook(cases, pending, updates):
    by_incident = {}
    for update in updates:
        by_incident.setdefault(update["incident_id"], []).append(update)
    lines = ["# План действий по инцидентам", "",
             "SOC — центр мониторинга безопасности. Решение принимает оператор. "
             "Каждая карточка содержит рекомендации, выданные в момент прогноза.", "",
             "В коде `OBS-8-1` число 8 означает шаг обнаружения, 1 — номер нового эпизода на этом шаге. "
             "По этому коду можно найти прогноз и фактические измерения в [отчёте](../run_summary.md).", "",
             "Sigma ищет запись по признакам в журнале GNet9. YARA проверяет учебный файл-маркер. "
             "Suricata описывает сетевое оповещение для наблюдаемого адреса. "
             "В карточке перечислены только сформированные правила.", ""]
    if cases:
        lines += ["**Сигнал n → проверка на n+1 → прогноз → решение человека → сверка с замерами**", "",
                  "Сначала проверьте услуги Gold, затем Silver и Bronze. Уточнения датчиков показаны "
                  "со временем наблюдения и сохраняют исходную гипотезу выпуска.", "",
                  "| Эпизод | Цель | Сигнал → выпуск, с | Техника при выпуске |", "|---|---|---:|---|"]
        for case in cases:
            tech = ", ".join(r.get("technique_id") or "не определена" for r in case["classifications"])
            lines.append(f"| [{case['incident_id']}](#{case['incident_id']}) | {', '.join(case['target_ids'])} | "
                         f"{case['detected_time_seconds']} → {case['issued_time_seconds']} | {tech or '—'} |")
        lines.append("")
    if not cases:
        lines += ["За этот прогон система не выпустила плана действий по отдельному инциденту.", ""]
    for case in cases:
        targets = ", ".join(case["target_ids"])
        label = case["incident_id"] or "эпизод без идентификатора"
        lines += [f'<a id="{label}"></a>', "", f"## {targets} · {label}", "",
                  f"Сигнал — шаг {case['detected_step']} ({case['detected_time_seconds']} с). "
                  f"План выдан на шаге {case['issued_step']} ({case['issued_time_seconds']} с).", ""]
        hypotheses = [ATTACK_KIND_DISPLAY_NAMES.get(row.get("kind"), row.get("kind") or "не определена")
                      + (f" ({row['technique_id']})" if row.get("technique_id") else "")
                      for row in case["classifications"]]
        if hypotheses:
            lines += ["**Гипотеза датчика.** " + ", ".join(dict.fromkeys(hypotheses)), ""]
        stages = [" / ".join(step.get("evidence_levels", [])) + " · " + step["label_ru"]
                  for step in case["kill_chain"] if step.get("status") == "hypothesis"]
        if stages:
            lines += ["Предполагаемые этапы по показаниям датчиков — " + ", ".join(stages) + ".", ""]
        prior = [row.get("technique_id") for row in case["classifications"]]
        for update in by_incident.get(case["incident_id"], ()):
            if update["techniques"] != prior:
                prior = update["techniques"]
                names = ", ".join(t or "не определена" for t in prior)
                lines += [f"Уточнение на шаге {update['step']} ({update['time_seconds']} с) — {names}.", ""]
        for row in case["classifications"]:
            if row.get("origin_hypothesis"):
                lines += [format_origin(row), ""]
        gold = next((t for t in case["sla_observation"].get("tiers", ()) if t.get("sla_grade") == "gold"), {})
        if gold.get("sla_compliant_flow_count") is not None and gold.get("flow_count"):
            lines += [f"**Gold при выпуске.** По сети выполнили SLA "
                      f"{gold['sla_compliant_flow_count']} из {gold['flow_count']} потоков.", ""]
        for obj in case["target_objectives"]:
            dependencies = obj.get("dependencies", [])
            total = sum(d["flow_count"] for d in dependencies)
            count = sum(d["flow_count"] for d in dependencies if d["grade"] == "gold")
            if total:
                lines += [f"Через {obj['target_id']} проходит {count} Gold из {total} потоков.", ""]
            breach = obj.get("first_forecast_breach_seconds")
            if breach is not None:
                lines += [f"Первое прогнозируемое нарушение на {obj['target_id']} — в {breach:g} с от начала опыта.", ""]
        if case["ambiguous_observation"]:
            lines += ["Несколько наблюдений могли относиться к разным воздействиям.", ""]
        steps = list(case["steps_ru"])
        first = case["primary_action_ru"] or next(iter(steps), None)
        if first:
            lines += [f"**Первое действие.** {first}", ""]
        game = case["game_theory"]
        cost = describe_defense_cost(game, case["recommended_action"])
        if cost:
            lines += [cost, ""]
        lines += ["<details>", "<summary>Показатели, действия, затраты и правила</summary>", ""]
        for obj in case["target_objectives"]:
            lines += [format_target_objective(obj), ""]
        if first and first not in steps:
            steps.insert(0, first)
        lines += [f"{i}. {step}" for i, step in enumerate(steps, 1)]
        options = format_defense_options(game)
        if options:
            lines += ["", options]
        if case["source_confirmation_required"]:
            lines += ["", "Перед ограничением доступа подтвердите источник по журналам."]
        lines += ["", "**Правила для проверки**", ""]
        for rule in case["rules"]:
            identifier = rule.get("id", rule.get("sid"))
            lines.append(f"- {rule['target_id']} · [{rule['format']}]({rule['file']}) · `{identifier}`")
        if not case["rules"]:
            lines.append("Для этого эпизода правила не сформированы.")
        lines += ["", "</details>", ""]
    if pending:
        lines += ["## Сигналы на последнем шаге", "",
                  "Прогон закончился до выдачи плана по следующим сигналам.", ""]
        lines.extend(f"- {p['incident_id']} · {', '.join(p['target_ids'])}" for p in pending)
    return "\n".join(lines) + "\n"


def _write_optional(path: Path, content: str) -> None:
    if content:
        path.write_text(content, encoding="utf-8", newline="\n")
    else:
        path.unlink(missing_ok=True)


def _sigma_id(field: str, value: str) -> str:
    return str(uuid5(NAMESPACE_OID, f"gnet9.sigma.{field}.{value}"))


def _sigma_rule(field: str, value: str, mitre_url: str | None) -> str:
    rule_id = _sigma_id(field, value)
    reference = f"references:\n    - '{mitre_url}'\n" if mitre_url else ""
    tags = f"tags:\n    - 'attack.{value.lower()}'\n" if mitre_url else ""
    return (
        f"title: 'GNet9 Observation {value}'\n"
        f"id: '{rule_id}'\n"
        "status: 'experimental'\n"
        "description: 'Отбирает наблюдаемые гипотезы локального стенда GNet9.'\n"
        f"{reference}"
        "logsource:\n"
        "    product: 'gnet9'\n"
        "    service: 'simulation'\n"
        "    definition: 'Импортировать observations.jsonl как записи JSON.'\n"
        "detection:\n"
        "    selection:\n"
        f"        {field}: '{value}'\n"
        "        classification_source:\n"
        f"            - '{CLASSIFICATION_SOURCE}'\n"
        "    condition: 'selection'\n"
        "falsepositives:\n"
        "    - 'Допустимые отклонения с теми же признаками.'\n"
        "level: 'informational'\n"
        f"{tags}"
    )


def _user_execution_yara_rule() -> str:
    literal = json.dumps(USER_EXECUTION_FIXTURE)
    size = len(USER_EXECUTION_FIXTURE.encode("ascii"))
    return (
        "rule gnet9_synthetic_user_execution {\n"
        "    meta:\n"
        '        description = "Matches the benign GNet9 simulation fixture"\n'
        '        technique_id = "T1204"\n'
        '        scope = "gnet9_synthetic_fixture"\n'
        "    strings:\n"
        f"        $fixture = {literal}\n"
        "    condition:\n"
        f"        $fixture at 0 and filesize == {size}\n"
        "}\n"
    )


def _suricata_syn_rule(destination: str, rate: int, *, sid: int) -> str:
    # Один отсчёт порога соответствует средней интенсивности за секунду модели.
    return (
        f'alert tcp any any -> {destination} any (msg:"GNet9 simulated SYN rate"; '
        f"tcp.flags:S,CE; threshold:type both,track by_dst,count {rate},seconds 1; "
        f"sid:{sid}; rev:1;)\n"
    )
