import networkx as nx
import pytest

from src.gnet9.source_origin import classify_origin, read_destination_counts, read_port_counts


@pytest.fixture
def inventory():
    graph = nx.Graph()
    graph.add_node("a", level="L1")
    graph.add_node("b", role="core-router", is_operator_border=True)
    graph.add_node("c", role="aggregation-switch")
    graph.add_node("d", role="service-server")
    graph.add_edges_from([("a", "b"), ("b", "c"), ("c", "d")])
    return graph


def frames(graph, path):
    baseline = {(u, v): 100 for u in graph for v in graph[u]}
    alarm, issue = baseline.copy(), baseline.copy()
    for pair in zip(path, path[1:]):
        alarm[pair] += 300
        issue[pair] += 450
    return baseline, alarm, issue


@pytest.mark.parametrize(("path", "origin"), [("abcd", "subscriber"), ("bcd", "external"),
                                             ("dcba", "unknown"), ("", "unknown")])
def test_origin_from_directional_counts_only(inventory, path, origin):
    observation = classify_origin(inventory, "d", *frames(inventory, path), 2)
    assert observation["origin"] == origin
    if origin != "unknown":
        assert observation["observed_path"] == list(path)
        assert observation["ports"][0]["issue_pps"] == 275


@pytest.mark.parametrize("problem", ["missing", "one_window", "fork", "unmatched", "cycle"])
def test_incomplete_or_conflicting_ports_abstain(inventory, problem):
    inventory.add_node("e", role="core-router")
    inventory.add_edges_from([("e", "b"), ("e", "c")])
    baseline, alarm, issue = frames(inventory, "bcd")
    if problem == "missing":
        del issue["a", "b"]
    elif problem == "one_window":
        alarm["b", "c"] = 100
    elif problem == "fork":
        alarm["e", "c"], issue["e", "c"] = 400, 550
    elif problem == "unmatched":
        alarm["b", "c"], issue["b", "c"] = 1800, 1700
    else:
        for pair in [("e", "b"), ("c", "e")]:
            alarm[pair], issue[pair] = 400, 550
    assert classify_origin(inventory, "d", baseline, alarm, issue, 2)["origin"] == "unknown"


def test_only_port_counters_are_read():
    row = {"source": "a", "target": "b", "port_packets": [3, 7], "scenario_origin": "external"}
    expected = {("a", "b"): 3, ("b", "a"): 7}
    assert read_port_counts({"edges": [row]}) == expected
    assert read_port_counts({"edge_ids": [["a", "b"]], "edge_port_packets": [[3, 7]]}) == expected
    assert read_port_counts({"edge_ids": [["a", "b"]], "edge_vectors": [[3, 7]]}) == {}


def test_boundary_does_not_hide_many_small_inflows(inventory):
    for i in range(10):
        inventory.add_node(str(i), level="L1")
        inventory.add_edge(str(i), "b")
    baseline, alarm, issue = frames(inventory, "bcd")
    for i in range(10):
        alarm[str(i), "b"] += 30
        issue[str(i), "b"] += 45
    assert classify_origin(inventory, "d", baseline, alarm, issue, 2)["origin"] == "unknown"


def test_ambiguous_incidents_at_one_target_abstain(inventory):
    assert classify_origin(inventory, "d", *frames(inventory, "abcd"), 2, ambiguous=True)["origin"] == "unknown"


@pytest.mark.parametrize(("increments", "expected"), [
    ((300, 450), "external"), ((0, 0), "router_local"), ((300, 0), "unknown"),
    ((70, 180), "unknown"), ((None, 450), "unknown"),
])
def test_boundary_rx_discriminates_external_from_local(inventory, increments, expected):
    inventory.nodes["b"]["external_port_id"] = "port-7"
    key = "port-7", "b"
    ref, alarm, issue = frames(inventory, "bcd")
    ref[key] = 100
    for frame, change in zip((alarm, issue), increments):
        if change is not None:
            frame[key] = 100 + change
    value = classify_origin(inventory, "d", ref, alarm, issue, 2)
    assert value["origin"] == expected
    if expected != "unknown":
        assert value["external_ingress"]["alarm_pps"] == (100 + increments[0]) / 2
        assert value["observed_path"] == ["b", "c", "d"] and not value["source_confirmed"]


def test_competing_external_and_internal_inputs_abstain(inventory):
    inventory.nodes["b"]["external_port_id"] = "port-7"
    frames_by_time = frames(inventory, "abcd")
    for window, count in zip(frames_by_time, (100, 400, 550)):
        window["port-7", "b"] = count
    assert classify_origin(inventory, "d", *frames_by_time, 2)["origin"] == "unknown"


@pytest.mark.parametrize(("to_d", "origin"), [((300, 450), "external"), ((0, 0), "router_local"),
                                              ((150, 225), "mixed"), ((100, 350), "mixed")])
def test_target_balance_subtracts_reference_and_excludes_other_destinations(inventory, to_d, origin):
    inventory.nodes["b"]["external_port_id"] = "wan"
    rx = "wan", "b"
    windows = frames(inventory, "bcd")
    by_destination = []
    for window, delta, other in zip(windows, (0, *to_d), (100, 800, 1400)):
        bucket = {"d": 3 + delta, "other": other}
        window[rx] = sum(bucket.values())
        by_destination.append({rx: bucket})
    result = classify_origin(inventory, "d", *windows, 2, destination_frames=by_destination)
    assert result["origin"] == origin
    for index, name in enumerate(("alarm", "issue")):
        estimate = result["contributions"][name]
        total = (150, 225)[index]
        assert estimate["external_pps"] == to_d[index] / 2
        assert estimate["router_local_pps"] == total - to_d[index] / 2
        assert estimate["external_percent"] == pytest.approx(100 * to_d[index] / 2 / total)


@pytest.mark.parametrize("partition", [None, {"d": -1, "other": 101}, {"d": 99}, {"d": True}])
def test_invalid_destination_sample_is_missing(partition):
    row = {"source": "wan", "target": "b", "port_packets": [100, 0], "rx_packets_by_destination": partition}
    assert read_destination_counts({"external_ports": [row]}) == {}


@pytest.mark.parametrize("problem", ["missing", "internal_input", "second_target_input", "wan_exceeds_target"])
def test_mixed_estimate_needs_complete_unambiguous_counts(inventory, problem):
    inventory.nodes["b"]["external_port_id"] = "wan"
    inventory.add_node("e", role="core-router")
    inventory.add_edge("e", "d")
    windows = frames(inventory, "bcd")
    partitions = []
    for window, n in zip(windows, (0, 150, 225)):
        if problem == "internal_input":
            window["a", "b"] += n
        if problem == "second_target_input":
            window["e", "d"] += n * 2 // 3
        if problem == "wan_exceeds_target":
            n *= 4
        window["wan", "b"] = n
        partitions.append({("wan", "b"): {"d": n}})
    if problem == "missing":
        partitions[-1] = {}
    result = classify_origin(inventory, "d", *windows, 2, destination_frames=partitions)
    assert result["origin"] == "unknown" and "contributions" not in result
