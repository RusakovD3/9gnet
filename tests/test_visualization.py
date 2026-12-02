"""Показанные значения должны совпадать с сохранёнными наблюдениями."""

from types import SimpleNamespace

import networkx as nx
import numpy as np
import pytest

from main import parse_args, _simulation_timing
from src.gnet9.address_visualizer import subscriber_address_groups
from src.gnet9.dynamics_charts import _link_load_summary, extract_dynamics_chart_series
from src.gnet9.network_layout import network_positions
from src.gnet9.topology_builder import GNetBaselineBuilder


def test_peak_load_uses_rate_at_each_step_not_largest_byte_count():
    graph = nx.Graph()
    graph.add_edge("a", "b", capacity_mbps=10)
    model = SimpleNamespace(graph=graph)
    def snapshot(step, byte_count, seconds):
        return {"step_index": step, "traffic": {"flows": [
            {"route": ["a", "b"], "wire_bytes": byte_count, "interval_seconds": seconds},
            {"route": ["a", "b"], "wire_bytes": 9000000, "interval_seconds": 1, "quarantined": True},
        ]}}
    rows, per_step = _link_load_summary(model, [snapshot(1, 1000000, 1), snapshot(2, 2000000, 10)])
    assert per_step == [80, 16]
    assert rows == [{"label": "a ↔ b", "utilization_percent": 80, "step_index": 1}]


def test_capacity_chart_reads_compact_saved_state_without_live_model():
    names = ["capacity_mbps", "speed_mbps"]
    compact = {"step_index": 4, "traffic": {"network_state": {
        "edge_metric_names": names, "edge_ids": [["a", "b"]], "edge_vectors": [[10, 8]]}}}
    full = {"step_index": 4, "traffic": {"network_state": {"edges": [
        {"source": "a", "target": "b", "metrics": dict(zip(names, [10, 8]))}]}}}
    assert _link_load_summary(None, [compact]) == _link_load_summary(None, [full])
    assert _link_load_summary(None, [compact])[0][0]["utilization_percent"] == 80


def test_sla_chart_shows_compliance_and_marks_missing_data():
    d = {"snapshots": [{"attacks": {"routing": {"by_sla": {"gold": {"availability_ratio": 1}}},
                         "sla_restoration": {"tiers": [
                             {"sla_grade": "gold", "flow_count": 10, "sla_compliant_flow_count": 9}]}},
                         "koopman": {"kalman_filter": {"applied_to_nominal_observation": False}}}]}
    series = extract_dynamics_chart_series(d)
    assert "gold_availability_percent" not in series
    assert series["gold_sla_percent"] == [90]
    assert np.isnan(series["silver_sla_percent"][0])
    assert series["kalman_applied"] == [False]


def test_address_groups_cover_all_subscribers_without_invented_attachments():
    from src.gnet9.addressing import build_ip_address_plan
    model = GNetBaselineBuilder().build()
    groups = subscriber_address_groups(build_ip_address_plan(model)["devices"])
    assert len(groups) == 6
    assert sum(len(rows) for rows in groups.values()) == 480
    assert all(len({d["home_access"] for d in rows}) == 2 for rows in groups.values())
    rows = groups["10.1.1.0/24"]
    assert rows[0]["ip"] == "10.1.1.1" and rows[-1]["ip"] == "10.1.1.80"
    original = {n: a["pos"] for n, a in model.graph.nodes(data=True) if "pos" in a}
    positions = network_positions(model)
    assert len(positions) == len(model.graph)
    assert original == {n: a["pos"] for n, a in model.graph.nodes(data=True) if "pos" in a}


def test_default_demo_has_longer_training_and_explicit_clock():
    args = parse_args(["--attack-scenario", "predictive-demo"])
    assert _simulation_timing(args) == (160, 2)
    assert args.attack_start_step == 70
    # Пользовательское расписание остаётся главным.
    explicit = parse_args(["--attack-scenario", "predictive-demo", "--dynamics-steps", "100", "--attack-start-step", "50"])
    assert _simulation_timing(explicit) == (100, 2)
    assert explicit.attack_start_step == 50


def test_active_attack_and_nominal_queues_are_labelled_truthfully():
    from src.gnet9.flow_details import _interactive_snapshot_summary
    model = SimpleNamespace(graph=nx.Graph())
    state = {"step_index": 1, "attacks": {"active": True, "events": [{"name_ru": "Перегрузка"}],
             "sla_restoration": {"tiers": [{"sla_grade": "gold", "flow_count": 10, "sla_compliant_flow_count": 9}]}},
             "incident_forecast": {"status": "monitoring", "horizons": []}}
    text = _interactive_snapshot_summary(state, [], {}, True, model)
    assert "НАБЛЮДАЕМОЕ ВОЗДЕЙСТВИЕ" in text
    assert "Гипотеза:" not in text and "ШТАТНОЕ НАБЛЮДЕНИЕ" not in text
    assert "90.00%" in text
    t0 = _interactive_snapshot_summary({"step_index": 0}, [], {}, True, model)
    assert "без потерь, очередей" not in t0
    assert "SLA золотого класса (качество услуг): нет данных" in t0


def test_topology_title_legend_and_nodes_are_readable_on_white():
    import matplotlib.pyplot as plt
    from matplotlib.colors import to_rgb
    from src.gnet9.flow_visualizer import _draw_legend, _style_axes, LEVEL_COLORS, SUBSCRIBER_STYLES

    fig, ax = plt.subplots()
    try:
        _style_axes(ax, "Схема сети")
        _draw_legend(ax, static=True, topology_only=True, applications=())
        legend = ax.get_legend()
        assert fig.get_facecolor()[:3] == ax.get_facecolor()[:3] == (1., 1., 1.)
        assert legend.get_frame().get_facecolor()[:3] == (1., 1., 1.)
        colors = [ax.title.get_color(), legend.get_title().get_color(),
                  *(label.get_color() for label in legend.get_texts()),
                  *LEVEL_COLORS.values(), *(row["color"] for row in SUBSCRIBER_STYLES.values())]
        for color in colors:
            rgb = [((v + .055) / 1.055) ** 2.4 if v > .04045 else v / 12.92 for v in to_rgb(color)]
            luminance = sum(weight * v for weight, v in zip((.2126, .7152, .0722), rgb))
            assert 1.05 / (.05 + luminance) >= 4.5, color
    finally:
        plt.close(fig)


@pytest.mark.parametrize("target, mark", [(None, None), ("C1", "C1"), ("M1_01", "RAN1")])
def test_overview_map_counts_subscribers_at_their_access_nodes(tmp_path, monkeypatch, target, mark):
    import matplotlib.pyplot as plt
    from src.gnet9 import flow_visualizer

    model = GNetBaselineBuilder().build()
    figures = []
    monkeypatch.setattr(flow_visualizer, "save_figure", lambda fig, *args, **kw: figures.append(fig))
    forecast = {"target_ids": [target], "detected_time_seconds": 10, "issued_time_seconds": 15} if target else None
    flow_visualizer.draw_network_map(model, tmp_path / "topology.png", forecast=forecast, title_suffix="Опыт 1")
    fig, = figures
    try:
        labels = [text.get_text() for text in fig.axes[0].texts]
        assert fig.axes[0].get_title().endswith("Опыт 1")
        assert labels.count("40 абон.") == 12
        assert {"RAN1", "OLT6", "C1", "СЕРВЕР MEDIA"} <= set(labels)
        assert sum(len(c.get_offsets()) for c in fig.axes[0].collections) < 100
        assert model.graph.number_of_nodes() > 500
        if mark:
            assert any(f"Цель · {target}" in label and "Выпуск · 15 с" in label for label in labels)
            np.testing.assert_allclose(fig.axes[0].collections[-1].get_offsets(), [network_positions(model)[mark]])
        else:
            assert all("Первый прогноз" not in label for label in labels)
    finally:
        plt.close(fig)


def test_scheme_and_hover_describe_recommendations_on_fixed_routes(tmp_path, monkeypatch):
    from src.gnet9 import visualizer
    from src.gnet9.flow_details import _node_hover_text
    model = GNetBaselineBuilder().build()
    labels = []
    original_save = visualizer.save_figure
    def capture(figure, path):
        labels.extend(text.get_text() for axis in figure.axes for text in axis.texts)
        original_save(figure, path)
    monkeypatch.setattr(visualizer, "save_figure", capture)
    visualizer.GNetVisualizer(model).draw_layer_scheme(tmp_path / "layers.png")
    assert any("Маршруты фиксированы" in label for label in labels)
    assert not any("Защита меняет" in label for label in labels)
    arb = _node_hover_text(model, "ARB")
    assert "рекомендации человеку" in arb
    assert "переназначении" not in arb
    assert "при переназначении" not in _node_hover_text(model, "C1")
