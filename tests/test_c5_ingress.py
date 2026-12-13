"""Слепое сравнение двух неразличимых на внутренних портах нагрузок до SRV_MEDIA."""

import json
import random

import networkx as nx

from src.gnet9.dynamics import DynamicsConfig, simulate_stationary_dynamics
from src.gnet9.incident_forecast import issued_incident_cases
from src.gnet9 import packet_simulator
from src.gnet9.routing import shortest_data_path
from src.gnet9.run_report import build_run_summary
from src.gnet9.runtime_metrics import network_runtime_metrics
from src.gnet9.source_origin import classify_origin, format_origin, read_destination_counts, read_port_counts
from src.gnet9.topology_builder import GNetBaselineBuilder


def _anonymous_inventory(model, rng):
    port = model.graph.nodes["C5"]["external_port_id"]
    names = [*model.graph, port]
    rng.shuffle(names)
    ids = {node: str(i) for i, node in enumerate(names)}
    inventory = nx.Graph()
    for node, attrs in model.graph.nodes(data=True):
        inventory.add_node(ids[node], role=attrs.get("role"), level=attrs.get("level"),
                           is_operator_border=attrs.get("is_operator_border", False),
                           external_port_id=ids.get(attrs.get("external_port_id")))
    for a, b, attrs in model.graph.edges(data=True):
        inventory.add_edge(ids[a], ids[b], medium=attrs.get("medium"))
    return inventory, ids


def _anonymize_window(state, ids):
    counts = {(ids[a], ids[b]): count for (a, b), count in read_port_counts(state).items()}
    destinations = {(ids[a], ids[b]): {ids[d]: n for d, n in values.items()}
                    for (a, b), values in read_destination_counts(state).items()}
    return counts, destinations


def test_blind_c5_ingress_replay(tmp_path):
    model = GNetBaselineBuilder().build()
    rng = random.Random(731)
    inventory, ids = _anonymous_inventory(model, rng)
    port = model.graph.nodes["C5"]["external_port_id"]

    samples, answers = [], {}
    for origin in ("external", "router_local"):
        config = DynamicsConfig(attack_scenario="sequential", attack_origin=origin, attack_target="server",
                                normal_traffic_seed=44, attack_seed=44, attack_intensity="high",
                                step_count=24, step_seconds=2, snapshot_detail="summary", packet_detail="summary")
        snapshots = simulate_stationary_dynamics(model, config, compact_traffic_history=True,
                                                 detailed_flow_analysis=False)["snapshots"]
        for snapshot in snapshots:
            for case in issued_incident_cases(snapshot):
                target, = case["target_ids"]
                frames = []
                for step in (0, case["detected_step"], case["issued_step"]):
                    frames.append(_anonymize_window(snapshots[step]["traffic"]["network_state"], ids))
                token = rng.getrandbits(64)
                samples.append((token, ids[target], frames))
                answers[token] = (origin, case["issued_time_seconds"],
                                  case["interpretation"]["classifications"][0]["origin_hypothesis"])

    rng.shuffle(samples)
    predictions = {token: classify_origin(inventory, target, *[w[0] for w in frames], 2,
                                          destination_frames=[w[1] for w in frames]) for token, target, frames in samples}
    rx = ids[port], ids["C5"]
    evidence = []
    pairs = {}
    for token, target, frames in samples:
        expected, time, operational = answers[token]
        replay = predictions[token]
        assert replay["origin"] == operational["origin"] == expected
        assert replay["observed_path"] == [ids[n] for n in operational["observed_path"]]
        assert replay["external_ingress"]["issue_pps"] == operational["external_ingress"]["issue_pps"]
        assert not replay["source_confirmed"]
        assert replay["contributions"] == operational["contributions"]
        counts, destinations = zip(*frames)
        pairs.setdefault(time, {})[expected] = counts
        evidence.append({"issued_seconds": time, "scenario": expected, "blind_origin": replay["origin"],
                         "target": "SRV_MEDIA", "observations": operational})
        missing = dict(counts[-1])
        del missing[rx]
        assert classify_origin(inventory, target, *counts[:2], missing, 2, destination_frames=destinations)["origin"] == "unknown"
    assert len(evidence) == 4 and len(pairs) == 2
    for pair in pairs.values():
        for local, external in zip(pair["router_local"], pair["external"]):
            assert {k: v for k, v in external.items() if k != rx} == {k: v for k, v in local.items() if k != rx}
            assert local[rx] == 0
    (tmp_path / "c5_blind_replay.json").write_text(json.dumps(evidence, ensure_ascii=False, indent=2), encoding="utf-8")


def test_blind_simultaneous_destinations(tmp_path, monkeypatch):
    model = GNetBaselineBuilder().build()
    rng = random.Random(49321)
    inventory, ids = _anonymous_inventory(model, rng)
    media, data = "SRV_MEDIA", "SRV_DATA"
    port = model.graph.nodes["C5"]["external_port_id"]
    routes = {dest: shortest_data_path(model, "C5", dest) for dest in (media, data)}
    config = DynamicsConfig(attack_scenario="sequential", attack_origin="router_local", attack_target="server",
                            normal_traffic_seed=44, attack_seed=44, attack_intensity="high",
                            step_count=24, step_seconds=2, snapshot_detail="summary", packet_detail="summary")
    samples, key = [], {}
    for experiment in ("A", "B", "changing"):
        expected = {}

        def measure(model, flows, events=(), *, detail):
            # Стенд меняет только подаваемую нагрузку. На вход счётчиков подаются
            # обезличенные записи с направлением и объёмом, без разметки источников.
            offered = [f for f in flows if f.get("is_attack_traffic")]
            if not offered:
                return network_runtime_metrics(model, flows, events, detail=detail)
            step = offered[0]["step_index"]
            n = sum(f["packet_count"] for f in offered)
            share = {"A": 0.5, "B": 0, "changing": 0.25 if step in (7, 14) else 0.9}[experiment]
            wan_media = round(n * share)
            wan_data = n // 2 if experiment == "B" else 0
            loads = [(media, wan_media, True), (media, n - wan_media, False),
                     (data, wan_data, True), (data, n // 2 - wan_data, False)]
            current = [f for f in flows if not f.get("is_attack_traffic")]
            for dest, count, crosses_wan in loads:
                if count:
                    route = routes[dest]
                    current.append({"route": route, "wire_route": [port, *route] if crosses_wan else route,
                                    "packet_count": count, "wire_bytes": 84 * count, "interval_seconds": 2})
            expected[step] = (wan_media / 2, (n - wan_media) / 2, wan_data / 2)
            return network_runtime_metrics(model, current, events, detail=detail)

        monkeypatch.setattr(packet_simulator, "network_runtime_metrics", measure)
        run = simulate_stationary_dynamics(model, config, compact_traffic_history=True, detailed_flow_analysis=False)
        report = build_run_summary(run)
        snapshots = run["snapshots"]
        for case in report["consequence_forecast"]["records"]:
            row, = case["interpretation"]["classifications"]
            assert row["target_id"] == media
            signal, issue = case["detected_step"], case["issued_step"]
            frames = [_anonymize_window(snapshots[s]["traffic"]["network_state"], ids) for s in (0, signal, issue)]
            token = rng.getrandbits(64)
            samples.append((token, ids[row["target_id"]], frames))
            key[token] = (experiment, issue * 2, [expected[signal], expected[issue]], row)

    rng.shuffle(samples)
    answers = {}
    for token, target, frames in samples:
        counts, destinations = zip(*frames)
        answers[token] = classify_origin(inventory, target, *counts, 2, destination_frames=destinations)

    evidence, aggregates = [], {}
    for token, _, frames in samples:
        experiment, time, truth, row = key[token]
        result = answers[token]
        observed = row["origin_hypothesis"]
        assert result["origin"] == observed["origin"] == ("router_local" if experiment == "B" else "mixed")
        assert result["contributions"] == observed["contributions"]
        assert "пак/с" in format_origin(row)
        for name, (outside, local, other), (_, partition) in zip(("alarm", "issue"), truth, frames[1:]):
            estimate = result["contributions"][name]
            assert (estimate["external_pps"], estimate["router_local_pps"]) == (outside, local)
            assert estimate["external_percent"] == 100 * outside / (outside + local)
            assert estimate["router_local_percent"] == 100 * local / (outside + local)
            assert partition[ids[port], ids["C5"]].get(ids[data], 0) == other * 2
        aggregates[experiment, time] = [counts for counts, _ in frames]
        evidence.append(dict(experiment=experiment, issued_seconds=time, blind_origin=result["origin"],
                             true_pps_wan_local_other=truth, readings=observed))
    assert len(evidence) == 6
    for time in (16, 30):
        assert aggregates["A", time] == aggregates["B", time]
    (tmp_path / "destination_replay.json").write_text(json.dumps(evidence, ensure_ascii=False, indent=2), encoding="utf-8")
