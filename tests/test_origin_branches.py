"""Баланс независимых ветвей к одной цели по обезличенным показаниям."""

import networkx as nx
import pytest

from src.gnet9.source_origin import classify_origin, format_origin


def _windows(subscriber, outside, local):
    graph = nx.Graph()
    graph.add_node("a", level="L1")
    graph.add_node("b", role="aggregation-switch")
    graph.add_node("c", role="core-router", is_operator_border=True, external_port_id="w")
    graph.add_node("d", role="core-router")
    graph.add_node("e", role="service-server")
    graph.add_edges_from([("a", "b"), ("b", "e"), ("c", "d"), ("d", "e")])
    windows, partitions = [], []
    for scale in (0, 1, 2):
        counts = {(u, v): 100 for u in graph for v in graph[u]}
        counts["a", "b"] += subscriber * scale
        counts["b", "e"] += subscriber * scale
        counts["c", "d"] += (outside + local) * scale
        counts["d", "e"] += (outside + local) * scale
        received = {"e": 10 + outside * scale, "other": 4000 * scale}
        counts["w", "c"] = sum(received.values())
        windows.append(counts)
        partitions.append({("w", "c"): received})
    return graph, windows, partitions


@pytest.mark.parametrize("shares", [(400, 400, 400), (400, 600, 200), (1200, 200, 200),
                                    (600, 0, 200), (600, 200, 0)])
def test_distinct_inputs_account_for_each_source_even_with_dominant_subscriber(shares):
    graph, frames, partitions = _windows(*shares)
    result = classify_origin(graph, "e", *frames, 2, destination_frames=partitions)
    assert result["origin"] == "mixed"
    assert not result["source_confirmed"]
    assert sorted(result["observed_paths"]) == [["a", "b", "e"], ["c", "d", "e"]]
    assert result["observed_path"] == ["c", "d", "e"]
    for name, scale in (("alarm", .5), ("issue", 1)):
        estimate = result["contributions"][name]
        assert estimate["total_pps"] == sum(shares) * scale
        for key, count in zip(("subscriber", "external", "router_local"), shares):
            assert estimate[key + "_pps"] == count * scale
            assert estimate[key + "_percent"] == pytest.approx(100 * count / sum(shares))
    text = format_origin({"target_id": "e", "origin_hypothesis": result})
    assert "a → b → e" in text and "c → d → e" in text
    assert f"{shares[0]} пак/с" in text


@pytest.mark.parametrize("problem", ["disappearing", "unmatched", "missing", "shared", "negative", "incomplete"])
def test_unresolved_second_branch_cannot_be_ignored_or_attributed(problem):
    graph, frames, partitions = _windows(1200, 200, 200)
    alarm = frames[1]
    if problem == "disappearing":
        alarm["d", "e"] = 100
    if problem == "unmatched":
        alarm["a", "b"] += 300
    if problem == "missing":
        del alarm["c", "d"]
    if problem == "shared":
        graph.add_edge("b", "d")
        for index, frame in enumerate(frames):
            frame["b", "d"] = 100 + 400 * index
            frame["d", "b"] = 100
    if problem == "negative":
        partitions[1]["w", "c"].update(other=4250, e=-40)
    if problem == "incomplete":
        partitions[1] = {}
    result = classify_origin(graph, "e", *frames, 2, destination_frames=partitions)
    assert result["origin"] == "unknown"
    assert "contributions" not in result
