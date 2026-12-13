"""Проверка прогноза и правил через обычный запуск в каждом из шести опытов."""

import json
import re
from pathlib import Path
import sys

import pytest

from src.gnet9.topology_builder import GNetBaselineBuilder
from tools.check import prepare_smoke_workspace, run_command


@pytest.fixture(scope="module")
def graph():
    return GNetBaselineBuilder().build().graph


@pytest.mark.parametrize(("target_class", "origin"), [
    (target, origin) for target in ("subscriber", "router", "server") for origin in ("subscriber", "external")
] + [("server", "router_local")])
def test_scenario_exports_link_observation_forecast_decision_and_rules(tmp_path, origin, target_class, graph):
    checkout = tmp_path / "model"
    prepare_smoke_workspace(Path(__file__).resolve().parents[1], checkout)
    result = run_command(
        [sys.executable, "main.py", "--attack-origin", origin, "--attack-target", target_class,
         "--steps", "24", "--step-seconds", "2", "--intensity", "high", "--seed", "44"],
        cwd=checkout, log=tmp_path / "main.log",
    )
    assert result["exit_code"] == 0
    output = checkout / "output"
    rules = output / "detection_rules"
    report = json.loads((output / "run_summary.json").read_bytes())
    playbook = json.loads((rules / "soc_playbook.json").read_bytes())
    manifest = json.loads((rules / "manifest.json").read_bytes())

    observations = [json.loads(line) for line in (rules / "observations.jsonl").read_bytes().splitlines()]
    assert report["observation"]["ideal_t0_ok"]
    events = report["events"]
    assert events
    for event in events:
        assert (event["scenario_origin"], event["scenario_target"]) == (origin, target_class)
        path = event["scenario_path"]
        assert path[0] == event["scenario_source_id"] != event["target_id"]
        assert path[-1] == event["target_id"]
        target = graph.nodes[path[-1]]
        if target_class == "subscriber":
            assert target["level"] == "L1"
        else:
            assert target["role"] == {"router": "core-router", "server": "service-server"}[target_class]
        if origin == "external":
            assert path[0] not in graph and graph.nodes[path[1]]["role"] == "core-router"
            path = path[1:]
        elif origin == "router_local":
            assert graph.nodes[path[0]]["external_port_id"]
        else:
            assert graph.nodes[path[0]]["level"] == "L1"
        assert all(graph.has_edge(a, b) for a, b in zip(path, path[1:]))
        assert all(graph.nodes[node]["level"] == "L2" for node in path[1:-1])
    targets = {event["target_id"] for event in events}
    records = report["consequence_forecast"]["records"]
    assert records
    by_id = {case["incident_id"]: case for case in playbook["incidents"]}
    assert set(by_id) == {case["incident_id"] for case in records}
    checked_local = 0
    for record in records:
        case = by_id[record["incident_id"]]
        assert case["issued_step"] == case["detected_step"] + 1
        assert set(case["target_ids"]) <= targets
        assert case["source_confirmed"] is False
        assert "scenario_source_id" not in repr(case)
        assert case["game_theory"]["recommended_action"] == case["recommended_action"]
        assert max(p["horizon_seconds"] for p in record["horizons"]) >= 20
        assert all(p["target_time_seconds"] > case["issued_time_seconds"] for p in record["horizons"])
        assert case["target_objectives"] and record["target_objectives"]
        for obj in record["target_objectives"]:
            assert obj["target_id"] in case["target_ids"] and obj["criteria"]
            checked_local += sum(
                point.get("predicted_value") is not None and point.get("observed_value") is not None
                for criterion in obj["criteria"] for point in criterion.get("forecast", ())
            )
        assert any(row["technique_id"] for row in case["classifications"])
        for row in case["classifications"]:
            hypothesis = row["origin_hypothesis"]
            truth = next(e["scenario_path"] for e in events if e["target_id"] == row["target_id"])
            assert hypothesis["origin"] == origin, hypothesis
            assert hypothesis["observed_path"] == (truth[1:] if origin == "external" else truth)
            assert hypothesis["source_confirmed"] is False
            if origin in ("external", "router_local"):
                ingress = hypothesis["external_ingress"]
                assert ingress["from"] == graph.nodes["C5"]["external_port_id"] and ingress["to"] == "C5"
                assert (ingress["issue_pps"] > ingress["t0_pps"]) == (origin == "external")
            assert any(r["origin_hypothesis"] == hypothesis for r in record["interpretation"]["classifications"])
            assert any(r["origin_hypothesis"] == hypothesis and r["incident_id"] == case["incident_id"]
                       for r in observations)
        assert {rule["format"] for rule in case["rules"]} == {"Sigma", "Suricata"}
        for rule in case["rules"]:
            assert rule["target_id"] in case["target_ids"]
            content = (rules / rule["file"]).read_text(encoding="utf-8")
            if rule["format"] == "Sigma":
                document, = [doc for doc in content.split("---") if rule["id"] in doc]
                selector = re.search(r"^        (technique_id|attack_kind): '([^']+)'$", document, re.M)
                assert selector and any(
                    row["incident_id"] == case["incident_id"] and row["target_id"] == rule["target_id"]
                    and row["classification_source"] in document and row[selector[1]] == selector[2]
                    for row in observations
                )
            else:
                address = graph.nodes[rule["target_id"]]["ip_address"]
                assert any(f"sid:{rule['sid']};" in line and f" -> {address} any " in line
                           for line in content.splitlines())
    assert checked_local > 0
    assert any(p["evaluation_status"] == "scored" for record in records for p in record["horizons"])
    assert manifest["yara"]["rule_count"] == 0
    assert manifest["yara"]["reason"] == "no_synthetic_user_execution_fixture"
    assert not (rules / "gnet9.yar").exists()
