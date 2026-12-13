import csv
import json
from pathlib import Path
import re
import sys

import pytest

from main import _write_dynamics_json, export_attack_catalog, export_l1_monitoring, export_stationary_dynamics, parse_args
from src.gnet9.attacks import attack_catalog
from src.gnet9.constants import NETWORK_MAP_FILE, SUBSCRIBER_COUNT
from src.gnet9.detection_rules import export_detection_rules
from src.gnet9.dynamics import DynamicsConfig
from src.gnet9.topology_builder import GNetBaselineBuilder


def test_minimal_run_writes_all_linked_results(tmp_path, monkeypatch):
    import main

    root = Path(main.__file__).parent
    policy = tmp_path / "policies" / "l1_policies.d0sl"
    policy.parent.mkdir()
    policy.write_bytes((root / "policies" / policy.name).read_bytes())
    monkeypatch.setattr(main, "__file__", str(tmp_path / "main.py"))
    monkeypatch.setattr(sys, "argv", ["main.py", "--steps", "2"])
    directory = tmp_path / "output"
    (directory / "charts").mkdir(parents=True)
    for name in ("network_dynamics.json", "algorithm_dialogue.md", "algorithm_dialogue.json",
                 "charts/ip_address_map.png", "charts/koopman_consequences.png", "charts/event_timeline.png"):
        (directory / name).write_bytes(b"old export")
    (directory / "notes.md").write_bytes(b"personal")
    def unused(*args, **kwargs):
        pytest.fail("Штатный запуск выполнил расчёт для подробного экспорта")
    monkeypatch.setattr(main, "_write_dynamics_json", unused)
    monkeypatch.setattr("src.gnet9.dynamics_charts._link_load_summary", unused)
    monkeypatch.setattr("src.gnet9.dynamics.evaluate_route_stress", unused)
    main.main()

    charts = {"incident_overview.png", "arbitrator_signals.png", NETWORK_MAP_FILE}
    assert {p.name for p in (directory / "charts").glob("*.png")} == charts
    assert {p.name for p in directory.iterdir()} == {
        "charts", "detection_rules", "run_summary.json", "run_summary.md", "step_log.csv",
        "notes.md",
    }
    report = json.loads((directory / "run_summary.json").read_bytes())
    assert (directory / "notes.md").read_bytes() == b"personal"
    assert report["config"]["packet_detail"] == "summary"
    assert report["consequence_forecast"]["records"] == []
    assert report["files"]["detection_rules"] == "detection_rules/manifest.json"
    assert json.loads((directory / report["files"]["soc_playbook"]).read_bytes())["incidents"] == []
    assert report["observation"]["snapshot_count"] == 3
    links = re.findall(r"\]\(([^)]+)\)", (directory / "run_summary.md").read_text(encoding="utf-8"))
    for name in [*report["files"].values(), *links]:
        assert (directory / name).is_file(), name


def test_compact_run_preserves_forecasts_and_service_warning_scores():
    from dataclasses import replace
    from src.gnet9.dynamics import simulate_stationary_dynamics
    from src.gnet9.run_report import build_run_summary

    model = GNetBaselineBuilder().build()
    config = DynamicsConfig(attack_scenario="mitre-demo", step_count=8, step_seconds=2,
                            snapshot_detail="summary", packet_detail="flows")
    detailed = simulate_stationary_dynamics(model, config)
    compact = simulate_stationary_dynamics(model, replace(config, packet_detail="summary"),
                                           compact_traffic_history=True, detailed_flow_analysis=False)
    expected, actual = (build_run_summary(run) for run in (detailed, compact))
    assert actual["consequence_forecast"]["scored_points"] > 0
    for key in ("observation", "training", "consequence_forecast", "service_sla_forecast", "sla", "events"):
        assert actual[key] == expected[key], key
    assert {name for name in actual["files"] if name in {"koopman", "timeline"}} == {"koopman", "timeline"}
    for old, new in zip(detailed["snapshots"], compact["snapshots"]):
        assert old["incident_forecast"] == new["incident_forecast"]
        assert old["koopman"]["ideal_operator_fingerprint"] == new["koopman"]["ideal_operator_fingerprint"]
        assert "flows" not in new["traffic"]


def test_dynamics_json_replaces_only_a_complete_export(tmp_path: Path) -> None:
    path = tmp_path / "network_dynamics.json"
    payload = {"export_metadata": {"schema_version": 3}, "snapshots": [
        {"step_index": 0, "label": "эталон"}, {"step_index": 1, "missing": None},
    ]}
    _write_dynamics_json(path, payload)
    original = path.read_bytes()
    assert json.loads(original) == payload
    assert len([line for line in original.splitlines() if b'"step_index"' in line]) == 2
    corrupt = {**payload, "snapshots": [*payload["snapshots"], {"step_index": 2, "risk": float("nan")}]}
    with pytest.raises(ValueError):
        _write_dynamics_json(path, corrupt)
    assert path.read_bytes() == original
    assert list(tmp_path.iterdir()) == [path]


def test_l1_monitoring_csv_exports_single_access_field(tmp_path: Path) -> None:
    model = GNetBaselineBuilder().build()
    destination = tmp_path / "l1_monitoring.csv"

    export_l1_monitoring(model, destination)

    with destination.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == SUBSCRIBER_COUNT * 30
    assert "home_access" in rows[0]
    assert not {"secondary_access", "tertiary_access", "resilient_access_mode"} & set(rows[0])
    gold_mobile = next(
        row
        for row in rows
        if row["role"] == "mobile-subscriber" and row["sla_grade"] == "gold"
    )
    assert gold_mobile["home_access"]
    assert any("policies/l1_policies.d0sl" in note for note in model.notes)
    assert all("D:\\programming\\9gnet" not in note for note in model.notes)


def test_l1_streamed_csv_keeps_last_complete_export_on_error(tmp_path, monkeypatch):
    destination = tmp_path / "monitoring.csv"
    destination.write_bytes(b"previous complete export")
    def subscribers(model):
        yield "C1", {"monitoring": [{"second": 0}]}
        raise ValueError("incomplete monitoring")

    monkeypatch.setattr("main.iter_l1_subscribers", subscribers)
    with pytest.raises(ValueError, match="incomplete monitoring"):
        export_l1_monitoring(None, destination)
    assert destination.read_bytes() == b"previous complete export"
    assert list(tmp_path.iterdir()) == [destination]


@pytest.mark.parametrize("scenario", ["predictive-demo", "mitre-demo"])
def test_exported_attack_catalog_matches_custom_simulation_schedule(tmp_path: Path, scenario: str) -> None:
    model = GNetBaselineBuilder().build()
    config = DynamicsConfig(step_count=100, step_seconds=2, attack_scenario=scenario,
                            attack_start_step=50, attack_interval_steps=10)
    path = tmp_path / "catalog.json"
    export_attack_catalog(model, path, config)
    exported = json.loads(path.read_text(encoding="utf-8"))
    expected = json.loads(json.dumps(attack_catalog(model, scenario, config=config)))
    assert exported["scenarios"][scenario] == expected
    masks = exported["observation_signature_matrix"]["weighted_masks"]
    assert masks["step_seconds"] == config.step_seconds
    refs = masks["numeric_references"]
    assert refs["T1046"]["maximum_lag_seconds"] == 60
    assert refs["T1110.001"]["attempts_per_hour_per_account"] == 300


def test_compact_dynamics_export_keeps_runtime_flows_without_serializing_them(
    tmp_path: Path,
) -> None:
    model = GNetBaselineBuilder().build()
    destination = tmp_path / "network_dynamics.json"

    runtime = export_stationary_dynamics(
        model,
        destination,
        DynamicsConfig(
            step_count=1,
            snapshot_detail="summary",
            packet_detail="flows",
        ),
        packet_detail="summary",
    )
    with (tmp_path / "step_log.csv").open(encoding="utf-8-sig", newline="") as stream:
        journal = list(csv.DictReader(stream))
    assert [row["шаг"] for row in journal] == ["0", "1"]
    assert journal[1]["фаза"] == "обучение на исправной паре"
    assert journal[1]["переход_принят_в_обучение"] == "да"
    assert journal[1]["SLA_gold"] == "1.0"
    assert journal[1]["фильтр_применён"] == "да"
    assert journal[1]["решение"] == "наблюдать"
    exported = json.loads(destination.read_text(encoding="utf-8"))

    assert runtime["snapshots"][0]["traffic"]["flows"]
    assert "flows" not in exported["snapshots"][0]["traffic"]
    assert "packet_sample" not in exported["snapshots"][0]["traffic"]
    original_state = runtime["snapshots"][0]["traffic"]["network_state"]
    compact_state = exported["snapshots"][0]["traffic"]["network_state"]
    assert "nodes" not in compact_state and "edges" not in compact_state
    assert compact_state["node_ids"] == [n["id"] for n in original_state["nodes"]]
    assert compact_state["vertex_vectors"] == [list(n["metrics"].values()) for n in original_state["nodes"]]
    assert compact_state["edge_vectors"] == [list(e["metrics"].values()) for e in original_state["edges"]]
    assert exported["config"]["packet_detail"] == "summary"
    assert exported["config"]["runtime_packet_detail"] == "flows"
    assert exported["export_metadata"]["schema_version"] == 3
    summary = json.loads((tmp_path / "run_summary.json").read_text(encoding="utf-8"))
    assert summary["training"]["accepted_transitions_total"] == 1
    assert summary["consequence_forecast"]["issued_count"] == 0
    assert (tmp_path / "run_summary.md").is_file()
    rules = tmp_path / "detection_rules"
    report = json.loads((rules / "manifest.json").read_text(encoding="utf-8"))
    assert report["sigma"]["rule_count"] == report["suricata"]["rule_count"] == 0
    assert not (rules / "gnet9.rules").exists()


@pytest.mark.parametrize("detail", ["flows", "sample"])
def test_detailed_export_preserves_requested_packets_with_compaction_hint(tmp_path, detail):
    destination = tmp_path / "network_dynamics.json"
    model = GNetBaselineBuilder().build()
    export_stationary_dynamics(model, destination, DynamicsConfig(step_count=0, packet_detail=detail),
                               packet_detail=detail, include_charts=False, compact_traffic_history=True)
    exported = json.loads(destination.read_bytes())
    traffic = exported["snapshots"][0]["traffic"]
    assert exported["export_metadata"]["packet_detail"] == detail
    assert traffic["flows"]
    if detail == "sample":
        assert traffic["packet_sample"]


def test_attack_run_exports_local_rules_and_keeps_source_unconfirmed(tmp_path: Path) -> None:
    model = GNetBaselineBuilder().build()
    destination = tmp_path / "network_dynamics.json"
    runtime = export_stationary_dynamics(
        model, destination, DynamicsConfig(step_count=10, step_seconds=5, attack_scenario="mitre-demo"),
        detailed_output=False,
    )
    rules = tmp_path / "detection_rules"
    report = json.loads((rules / "manifest.json").read_text(encoding="utf-8"))
    assert report["yara"]["rule_count"] == 0
    sigma = (rules / "gnet9.yml").read_text(encoding="utf-8")
    assert "attack.t1499.001" in sigma
    logs = [json.loads(line) for line in (rules / "observations.jsonl").read_text(encoding="utf-8").splitlines()]
    assert any(row["technique_id"] == "T1499.001" for row in logs)
    signatures = (rules / "gnet9.rules").read_text(encoding="utf-8").splitlines()
    assert len(signatures) == 1
    assert signatures[0].startswith(f"alert tcp any any -> {model.graph.nodes['M1_01']['ip_address']} any")
    assert "tcp.flags:S,CE;" in signatures[0]
    active = [snapshot for snapshot in runtime["snapshots"] if snapshot["attacks"]["events"]]
    assert active
    for snapshot in active:
        trigger = snapshot["arbitrator"]["trigger_card"]
        assert trigger["source_confirmed"] is False
        assert "review_confirmed_attack_sources" not in trigger["controls"]

    export_stationary_dynamics(model, destination, DynamicsConfig(step_count=0), detailed_output=False)
    assert not (rules / "gnet9.rules").exists()
    assert not (rules / "gnet9.yml").exists()
    assert not (rules / "observations.jsonl").exists()


def test_rules_and_playbook_use_only_classification_after_detection(tmp_path: Path) -> None:
    early = {"step_index": 1, "time_seconds": 5, "incident_forecast": {"status": "pending"},
             "attacks": {"events": [{"target_id": "C1", "kind": "brute_force",
                                     "mitre_technique_id": "T1110.001"}]}}
    snapshot = {"step_index": 2, "time_seconds": 10, "incident_forecast": {
        "status": "issued", "issued_step": 2, "issued_time_seconds": 10,
        "detected_step": 1, "detected_time_seconds": 5, "target_ids": ["C2"],
        "horizons": [], "interpretation": {"classifications": [
            {"target_id": "C2", "level": "L2", "kind": "dos", "technique_id": "T1498.001"},
            {"target_id": "C2", "level": "L2", "kind": "unknown", "technique_id": None}],
            "kill_chain": [{"target_id": "C2", "level": "L2"}]}},
        "arbitrator": {"recommendation": {"steps_ru": ["Сверить журнал C2."]}}}
    export_detection_rules(None, [early, snapshot], tmp_path)
    logs = [json.loads(line) for line in (tmp_path / "observations.jsonl").read_text(encoding="utf8").splitlines()]
    assert [x["technique_id"] for x in logs] == ["T1498.001", None]
    assert all(x["detected_step"] == 1 and x["issued_step"] == 2 for x in logs)
    sigma = (tmp_path / "gnet9.yml").read_text(encoding="utf8")
    assert "technique_id: 'T1498.001'" in sigma and "T1110.001" not in sigma
    incidents = json.loads((tmp_path / "soc_playbook.json").read_text(encoding="utf8"))["incidents"]
    assert len(incidents) == 1
    case = incidents[0]
    assert case["kill_chain"] == [{"target_id": "C2", "level": "L2"}]
    assert case["steps_ru"] == ["Сверить журнал C2."]
    readable = (tmp_path / "soc_playbook.md").read_text(encoding="utf-8")
    assert "Сверить журнал C2." in readable and "[Sigma](gnet9.yml)" in readable
    assert case["rules"][0]["id"] in readable and "T1110.001" not in readable
    assert case["target_ids"] == ["C2"] and case["issued_time_seconds"] == 10
    ref, = case["rules"]
    assert ref["format"] == "Sigma" and ref["target_id"] == "C2"
    assert ref["id"] in (tmp_path / ref["file"]).read_text(encoding="utf8")


def test_playbook_for_issued_incident_does_not_change_with_future_observations(tmp_path):
    from types import SimpleNamespace
    import networkx as nx
    graph = nx.Graph()
    graph.add_node("A", ip_address="192.0.2.250")
    graph.add_node("B", ip_address="192.0.2.1")
    model = SimpleNamespace(graph=graph)
    def snapshot(target, step):
        return {"step_index": step, "time_seconds": step * 2, "incident_forecast": {
            "status": "issued", "detected_step": step - 1, "issued_step": step, "target_ids": [target],
            "horizons": [{"horizon_seconds": 2, "target_time_seconds": 2 * (step + 1),
                          "metrics": {"OBS.legitimate_loss_ratio": .2}}],
            "interpretation": {"classifications": [
                {"target_id": target, "kind": "syn_flood", "technique_id": "T1499.001"}]}}}
    first, later = snapshot("A", 2), snapshot("B", 4)
    def export(snapshots):
        export_detection_rules(model, snapshots, tmp_path)
        return json.loads((tmp_path / "soc_playbook.json").read_text(encoding="utf8"))["incidents"]
    first_case, = export([first])
    cases = export([first, later])
    assert first_case == cases[0] and len(cases) == 2
    assert "observed_metrics" not in first_case["expected_consequences"][0]
    alert, = [r for r in first_case["rules"] if r["format"] == "Suricata"]
    assert any(f"sid:{alert['sid']};" in line and "192.0.2.250" in line
               for line in (tmp_path / alert["file"]).read_text().splitlines())


def test_yara_rule_matches_only_the_benign_fixture_and_clears_on_rerun(tmp_path: Path) -> None:
    snapshot = {"step_index": 2, "time_seconds": 10, "incident_forecast": {
        "status": "issued", "detected_step": 1, "issued_step": 2, "target_ids": ["M1_01"],
        "horizons": [], "interpretation": {"classifications": [
            {"target_id": "M1_01", "kind": "user_execution", "technique_id": "T1204"}]}}}
    from src.gnet9.detection_rules import USER_EXECUTION_FIXTURE

    def marker(target, text):
        return {"sensor_node_id": target, "sample_text": text}

    snapshot["attacks"] = {"endpoint_file_observations": [
        marker("other", USER_EXECUTION_FIXTURE), marker("M1_01", "unrelated")]}
    future = {"step_index": 3, "attacks": {"endpoint_file_observations": [marker("M1_01", USER_EXECUTION_FIXTURE)]}}
    export_detection_rules(None, [snapshot, future], tmp_path)
    assert not (tmp_path / "gnet9.yar").exists()
    detected = {"step_index": 1, "attacks": {"endpoint_file_observations": [marker("M1_01", USER_EXECUTION_FIXTURE)]}}
    export_detection_rules(None, [detected, snapshot], tmp_path)

    report = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
    yara = report["yara"]
    assert yara["rule_count"] == 1
    assert yara["semantics"] == "benign_simulator_fixture_only"
    rule = (tmp_path / yara["file"]).read_text(encoding="utf-8")
    fixture = (tmp_path / yara["sample"]).read_bytes()
    literal, size = re.search(
        r'\$fixture = (".+")\n    condition:\n        \$fixture at 0 and filesize == (\d+)', rule,
    ).groups()
    marker = json.loads(literal).encode("ascii")
    assert len(fixture) == int(size) and fixture == marker
    assert b"GNET9_SYNTHETIC_USER_EXECUTION" in fixture and b"T1204" in fixture
    assert b"T1204" != marker

    export_detection_rules(None, [], tmp_path)
    assert not (tmp_path / yara["file"]).exists()
    assert not (tmp_path / yara["sample"]).exists()


@pytest.mark.parametrize("option,value", [
    ("--steps", "-1"), ("--steps", "0"), ("--steps", "1"), ("--steps", "1.5"),
    ("--step-seconds", "-1"), ("--step-seconds", "0"), ("--step-seconds", "11"),
    ("--step-seconds", "1.5"), ("--attacks", "mitre-demo"), ("--intensity", "extreme"),
    ("--reports-only", ""), ("--no-packet-simulation", ""),
])
def test_cli_rejects_invalid_run(option, value):
    with pytest.raises(SystemExit):
        parse_args([option, value] if value else [option])


@pytest.mark.parametrize("seconds", [1, 10])
@pytest.mark.parametrize("mode", ["none", "sequential", "overlap"])
def test_cli_accepts_short_runs_and_step_duration_boundaries(seconds, mode):
    args = parse_args(["--steps", "2", "--step-seconds", str(seconds), "--attacks", mode, "--intensity", "low"])
    assert (args.steps, args.step_seconds, args.attacks, args.intensity, args.show_flows) == (2, seconds, mode, "low", False)


def test_cli_defaults():
    assert vars(parse_args([])) == {"steps": 30, "step_seconds": 2, "attacks": "none", "intensity": "medium",
                                    "show_flows": False, "seed": 42, "attack_seed": 42,
                                    "attack_origin": None, "attack_target": None}


def test_random_seed_is_resolved_once_and_can_be_replayed(monkeypatch):
    monkeypatch.setattr("main.secrets.randbits", lambda bits: 713)
    random_demo = parse_args(["--show-flows", "--seed", "random"])
    assert random_demo.seed == random_demo.attack_seed == 713
    assert random_demo == parse_args(["--show-flows", "--seed", "713"])
    varied = parse_args(["--attack-seed", "43"])
    assert (varied.seed, varied.attack_seed) == (42, 43)
    with pytest.raises(SystemExit):
        parse_args(["--seed", "1.5"])


def test_show_flows_opens_window_with_same_steps_as_report(tmp_path, monkeypatch):
    import main
    from src.gnet9 import flow_visualizer

    policy = tmp_path / "policies" / "l1_policies.d0sl"
    policy.parent.mkdir()
    policy.write_bytes((Path(main.__file__).parent / "policies" / policy.name).read_bytes())
    monkeypatch.setattr(main, "__file__", str(tmp_path / "main.py"))
    monkeypatch.setattr(sys, "argv", ["main.py", "--show-flows", "--steps", "2"])
    calls = []

    def show(model, snapshots, *, rules_by_incident):
        report = json.loads((tmp_path / "output" / "run_summary.json").read_bytes())
        assert report["observation"]["snapshot_count"] == len(snapshots) == 3
        assert all(frame["traffic"]["flows"] for frame in snapshots)
        assert rules_by_incident == {}
        calls.append(model)

    monkeypatch.setattr(flow_visualizer, "show_service_flow_window", show)
    main.main()
    assert len(calls) == 1


def test_show_flows_defaults_to_demo_and_accepts_explicit_overrides():
    demo = parse_args(["--show-flows"])
    assert (demo.steps, demo.step_seconds, demo.attacks, demo.intensity) == (60, 2, "overlap", "high")
    manual = parse_args(["--attacks", "none", "--steps", "4", "--show-flows", "--intensity", "low"])
    assert (manual.steps, manual.attacks, manual.intensity) == (4, "none", "low")


@pytest.mark.parametrize("args", [
    ["--attack-origin", "external"], ["--attack-target", "server"],
    ["--attack-origin", "external", "--attack-target", "router", "--attacks", "none"],
])
def test_cli_rejects_incomplete_or_inactive_targeted_scenario(args):
    with pytest.raises(SystemExit):
        parse_args(args)


def test_cli_targeted_scenario_uses_sequential_schedule_by_default():
    args = parse_args(["--attack-origin", "subscriber", "--attack-target", "router"])
    assert (args.attack_origin, args.attack_target, args.attacks) == ("subscriber", "router", "sequential")
