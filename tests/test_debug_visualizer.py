import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.patches import FancyBboxPatch

from src.gnet9.arbitrator import aggregate_metric
from src.gnet9 import chart_style, plot_style
from src.gnet9.debug_visualizer import (DebugFlowWindow, PROCESS_BLOCKS, RuntimeCallTracer,
                                        export_debug_artifacts, _draw_process_graph)


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_interactive_and_empty_debug_graph_use_light_palette_under_dark_rc_settings():
    with plt.style.context("dark_background"):
        window = DebugFlowWindow({"nodes": [], "edges": []})
        try:
            for mode in ("process", "calls", "process"):
                window._set_mode(mode)
                assert window.fig.get_facecolor()[:3] == window.ax.get_facecolor()[:3] == (1., 1., 1.)
                assert to_rgb(window.ax.title.get_color()) == to_rgb(chart_style.TEXT)
                assert window.hover_note.get_bbox_patch().get_facecolor()[:3] == (1., 1., 1.)
                assert all(min(button.ax.get_facecolor()[:3]) > .8
                           for button in (window.calls_button, window.process_button))
                assert all(max(to_rgb(t.get_color())) < .75 for t in window.ax.texts)
            assert plot_style.BACKGROUND == chart_style.BACKGROUND
        finally:
            plt.close(window.fig)


def test_process_diagram_does_not_clip_any_block() -> None:
    figure, axis = plt.subplots()
    try:
        _draw_process_graph(axis)
        left, right = axis.get_xlim()
        bottom, top = axis.get_ylim()
        blocks = [patch for patch in axis.patches if isinstance(patch, FancyBboxPatch)]
        assert len(blocks) == len(PROCESS_BLOCKS)
        for block in blocks:
            bounds = block.get_bbox()
            assert left < bounds.x0 < bounds.x1 < right
            assert bottom < bounds.y0 < bounds.y1 < top
    finally:
        plt.close(figure)


def test_runtime_tracer_records_only_project_function_calls() -> None:
    tracer = RuntimeCallTracer(PROJECT_ROOT)
    with tracer:
        assert aggregate_metric({}, "L1", "sla_margin", "min", 1.0) == 1.0

    trace = tracer.to_dict()
    recorded = [node for node in trace["nodes"] if node["function"] == "aggregate_metric"]
    assert len(recorded) == 1
    assert recorded[0]["file"] == "src/gnet9/arbitrator.py"
    assert recorded[0]["calls"] == 1
    assert all(not node["file"].startswith("venv/") for node in trace["nodes"])


def test_debug_artifacts_include_diagrams_and_full_trace(tmp_path: Path) -> None:
    trace = {
        "elapsed_seconds": 0.125,
        "function_count": 2,
        "edge_count": 1,
        "nodes": [
            {"id": "main.py:main", "function": "main", "file": "main.py", "module": "main", "calls": 1, "total_time_ms": 125.0},
            {"id": "src/gnet9/dynamics.py:_snapshot", "function": "_snapshot", "file": "src/gnet9/dynamics.py", "module": "dynamics", "calls": 2, "total_time_ms": 80.0},
        ],
        "edges": [{"source": "main.py:main", "target": "src/gnet9/dynamics.py:_snapshot", "calls": 2}],
    }

    paths = export_debug_artifacts(trace, tmp_path)

    assert set(paths) == {"process", "calls", "trace", "process_json"}
    assert all(path.exists() and path.stat().st_size > 0 for path in paths.values())
    saved_trace = json.loads(paths["trace"].read_text(encoding="utf-8"))
    assert saved_trace["function_count"] == 2
    process = json.loads(paths["process_json"].read_text(encoding="utf-8"))
    assert len(process["blocks"]) == len(PROCESS_BLOCKS)
    assert any(block["block_id"] == "arb" for block in process["blocks"])
    arb = next(block for block in process["blocks"] if block["block_id"] == "arb")
    assert "рекомендации человеку" in arb["description"]
    assert "переназначении" not in arb["description"]
