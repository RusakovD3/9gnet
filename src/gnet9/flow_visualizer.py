"""Читаемая статическая и интерактивная визуализация сервисного трафика."""

from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path
import textwrap
from typing import Any

import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from matplotlib.patheffects import withStroke
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from matplotlib.widgets import Button, Slider
import numpy as np

from . import chart_style
from .constants import SERVICE_DISPLAY_NAMES
from .flow_details import (FLOW_SHORT_LABELS, _flow_summary, _flow_is_visible,
                           _interactive_snapshot_summary, _interactive_status_sections,
                           _node_hover_text)
from .network_layout import network_positions as _positions
from .plot_style import (AMBER, BACKGROUND, BLUE, BORDER, GREEN, MUTED, PANEL, PURPLE,
                         RED, SELECTED, SURFACE, TEXT, save_figure)
from .security_panel import SecurityPanel
from .security_dashboard import ATTACK_COLORS, build_security_dashboard, peak_security_step


FLOW_COLORS = {
    "RTP_OPUS": BLUE, "RTP_VLC_AV": "#826130", "FTP_DATA": GREEN,
    "DNS": PURPLE, "RTP_TELEMOST": "#197888", "LIVE_HLS": "#576587",
    "ATTACK_DOS": ATTACK_COLORS["dos"], "ATTACK_DDOS": ATTACK_COLORS["ddos"],
    "ATTACK_SYN": ATTACK_COLORS["syn_flood"], "ATTACK_DNS": ATTACK_COLORS["dns_flood"],
    "ATTACK_APPLICATION": ATTACK_COLORS["application_flood"],
}
LEVEL_COLORS = {"L0": GREEN, "L2": BLUE, "L7": AMBER, "L8": MUTED}
NODE_SIZES = {"L0": 175, "L2": 64, "L7": 105, "L8": 28}
SUBSCRIBER_STYLES = {
    "mobile-subscriber": {"color": "#007181", "marker": "o", "label": "Мобильные абоненты (М)"},
    "fixed-subscriber": {"color": AMBER, "marker": "s", "label": "Фиксированные абоненты (Ф)"},
}


def aggregate_flow_edges(flows: list[dict[str, Any]]) -> dict[frozenset[str], dict[str, Any]]:
    """Суммировать потоки, байты и приложения на каждой пройденной связи."""
    result = defaultdict(lambda: {"flow_count": 0, "wire_bytes": 0, "applications": Counter()})
    for flow in flows:
        if not _flow_is_visible(flow):
            continue
        route = flow.get("route", [])
        for source, target in zip(route, route[1:]):
            key = frozenset((source, target))
            item = result[key]
            item["flow_count"] += 1
            item["wire_bytes"] += int(flow.get("wire_bytes", 0))
            item["applications"][flow.get("application", "unknown")] += 1
    return dict(result)


def draw_service_flow_map(
    model,
    flows: list[dict[str, Any]],
    path: Path,
    *,
    title_suffix: str = "",
) -> None:
    """Сохранить сеть с наблюдаемыми потоками текущего шага."""
    draw_network_map(model, path, flows=flows, title_suffix=title_suffix)


def draw_network_map(model, path: Path, *, flows=None, title_suffix="", forecast=None) -> None:
    """Сохранить обзор оборудования или карту отдельных потоков выбранного шага."""
    pos = _positions(model)
    if flows is None:
        _draw_network_overview(model, pos, path, forecast, title_suffix)
        return
    loads = aggregate_flow_edges(flows)
    max_bytes = max(1, max((item["wire_bytes"] for item in loads.values()), default=0))
    fig, ax = plt.subplots(figsize=(24, 15))
    fig.subplots_adjust(bottom=0.055, left=0.014, right=0.755, top=0.93)
    title = "GNet9 · потоки и нагрузка текущего шага"
    _style_axes(ax, f"{title}\n{title_suffix}" if title_suffix else title)
    _draw_access_zones(ax, model, pos)
    _draw_topology(ax, model.graph, pos, loads=loads, max_bytes=max_bytes)
    _draw_labels(ax, model.graph, pos)
    _set_topology_view(ax, pos)
    _draw_legend(ax, static=True, applications={f.get("application") for f in flows})
    ax.text(1.018, .98, _flow_summary(flows), transform=ax.transAxes, va="top", fontsize=9.2, color=TEXT,
            bbox={"boxstyle": "round,pad=0.5", "fc": PANEL, "ec": BORDER, "alpha": .92})
    save_figure(fig, path)


def _draw_network_overview(model, pos, path, forecast, title_suffix):
    graph = model.graph
    visible = graph.subgraph(n for n, a in graph.nodes(data=True) if a.get("level") not in {"L1", "L8"})
    groups = Counter(a["home_access"] for _, a in graph.nodes(data=True) if a.get("level") == "L1")
    fig, ax = plt.subplots(figsize=(16, 8))
    fig.subplots_adjust(left=.035, right=.78, bottom=.08, top=.88)
    title = "GNet9 · схема сети"
    _style_axes(ax, f"{title}\n{title_suffix}" if title_suffix else title)
    _draw_topology(ax, visible, pos)
    _draw_labels(ax, visible, pos, compact=True)
    _set_topology_view(ax, {n: pos[n] for n in visible})
    for access, count in groups.items():
        x, y = pos[access]
        ax.annotate(f"{count} абон.", (x, y), xytext=(0, -11), textcoords="offset points",
                    va="top", ha="center", color=MUTED, fontsize=8)
    _draw_legend(ax, static=True, topology_only=True, applications=())
    lines = ["Состав сети", f"{sum(groups.values())} абонентов",
             f"{sum(a.get('level') == 'L2' for _, a in visible.nodes(data=True))} сетевых устройств",
             f"{len(model.servers)} сервера · {len(model.services)} услуг"]
    if forecast:
        lines += ["", "Первый прогноз последствий",
                  f"Сигнал · {forecast['detected_time_seconds']:g} с",
                  f"Выпуск · {forecast['issued_time_seconds']:g} с"]
        marked = set()
        for target in forecast.get("target_ids", ()):
            access = graph.nodes[target].get("home_access") if target in graph else None
            node = access if access in visible else target
            lines.append(f"Цель · {target} (через {access})" if node != target else f"Цель · {target}")
            if node in visible:
                marked.add(node)
        if marked:
            ax.scatter(*zip(*(pos[n] for n in sorted(marked))), s=340, facecolors="none",
                       edgecolors=PURPLE, linewidths=2, linestyles="--", zorder=8)
            lines.append("Пунктирный контур на схеме")
    ax.text(1.018, .99, "\n".join(lines), transform=ax.transAxes, va="top", fontsize=10,
            linespacing=1.45, color=TEXT)
    save_figure(fig, path)


class ServiceFlowWindow:
    """Интерактивное окно трафика с выбором и просмотром точного шага."""

    def __init__(self, model, snapshots: list[dict[str, Any]], *, particles_per_frame: int = 52,
                 rules_by_incident=None) -> None:
        if not any(isinstance(snapshot.get("traffic", {}).get("flows"), list) for snapshot in snapshots):
            raise ValueError("Для интерактивного окна требуется packet_detail='flows' или 'sample'")
        usable = list(snapshots)
        self.model = model
        self.snapshots = usable
        self.pos = _positions(model)
        # Число частиц ограничено: визуальная плотность сохраняется, а окно
        # остаётся отзывчивым и на длинном 20-секундном горизонте прогноза.
        self.particles_per_frame = min(52, max(1, particles_per_frame))
        # Окно открывается на точном снимке t0; анимация начинается только
        # после явного нажатия пользователем кнопки «Продолжить».
        self.paused = True
        self.frame_in_step = 0
        self.frames_per_step = 32
        self.step_index = 0
        self._syncing_slider = False
        # Сценарная разметка пакетов раскрыла бы путь до выпуска гипотезы.
        # Толщину нормируем по уже просмотренной части опыта, без будущих пиков.
        self.edge_loads = []
        self.peak_bytes = []
        peak = 1
        self.incidents = []
        for index, snapshot in enumerate(usable):
            loads = aggregate_flow_edges(self._map_flows(snapshot))
            self.edge_loads.append(loads)
            peak = max(peak, max((item["wire_bytes"] for item in loads.values()), default=0))
            self.peak_bytes.append(peak)
            for case in snapshot.get("incident_forecast", {}).get("pending_cases", ()):
                for target in case["target_ids"]:
                    self.incidents.append((index, f"{case['incident_id']}:{target}"))

        # The main network area is intentionally wider than the side panels:
        # 480 endpoints are readable without zooming into a single access group.
        self.fig, self.ax = plt.subplots(figsize=(28, 16))
        self.fig.subplots_adjust(bottom=0.205, right=0.615, left=0.018, top=0.92)
        self.status_ax = self.fig.add_axes([0.640, 0.145, 0.345, 0.750])
        self.legend_ax = self.fig.add_axes([0.018, 0.105, 0.595, 0.085])
        self.help_ax = self.fig.add_axes([0.640, 0.025, 0.345, 0.100])
        for panel_ax in (self.status_ax, self.legend_ax, self.help_ax):
            panel_ax.set_axis_off()
            panel_ax.set_facecolor("none")
        _style_axes(self.ax, "GNet9 · потоки по шагам")
        _draw_access_zones(self.ax, model, self.pos)
        _draw_topology(self.ax, model.graph, self.pos)
        _draw_labels(self.ax, model.graph, self.pos, compact=True, interactive=True)
        _set_topology_view(self.ax, self.pos)
        _draw_legend(self.legend_ax, compact=True, dashboard=True)

        self.edge_segments = {frozenset((a, b)): (self.pos[a], self.pos[b]) for a, b in model.graph.edges}
        self.flow_lines = LineCollection([], alpha=.88, zorder=3)
        self.ax.add_collection(self.flow_lines)

        self.particle_glow = self.ax.scatter([], [], s=[], c=[], alpha=0.18, linewidths=0, zorder=7)
        self.particles = self.ax.scatter([], [], s=[], c=[], edgecolors="white", linewidths=0.45, zorder=8)
        self.attack_targets = self.ax.scatter(
            [], [], s=[], facecolors="none", edgecolors=RED, linewidths=2.8, alpha=0.95, zorder=15
        )
        self.warning_targets = self.ax.scatter(
            [], [], s=[], facecolors="none", edgecolors=PURPLE, linewidths=2.2,
            linestyles="--", alpha=0.95, zorder=14,
        )
        self.attack_routes = LineCollection([], linewidths=2.4, alpha=.80, zorder=10)
        self.ax.add_collection(self.attack_routes)
        self.selected_routes = LineCollection([], linewidths=4.8, alpha=.95, zorder=11)
        self.ax.add_collection(self.selected_routes)
        self.route_arrows = []
        self.attack_sources = self.ax.scatter([], [], s=160, marker="s", facecolors="none",
                                             edgecolors=TEXT, linewidths=2, zorder=16)
        self.selected_target = self.ax.scatter([], [], s=650, facecolors="none", linewidths=3, zorder=17)
        self.attack_location = self.legend_ax.text(.995, .58, "", transform=self.legend_ax.transAxes, color=TEXT,
                                            fontsize=9.5, zorder=20, ha="right", va="center",
                                            bbox={"fc": PANEL, "ec": BORDER, "alpha": .96, "pad": 4})
        panel_style = {"boxstyle": "round,pad=0.55", "fc": PANEL, "ec": BORDER, "alpha": 0.96}
        self.status_cards = []
        top = 1.0
        for height in (0.205, 0.205, 0.235, 0.205, 0.150):
            bottom = top - height
            panel = FancyBboxPatch((0, bottom + 0.01), 1.0, height - 0.018,
                                  transform=self.status_ax.transAxes, boxstyle="round,pad=0.008",
                                  facecolor=PANEL, edgecolor=BORDER, linewidth=1)
            self.status_ax.add_patch(panel)
            heading = self.status_ax.text(0.025, top - 0.018, "", va="top", fontsize=11.8,
                                          fontweight="bold", transform=self.status_ax.transAxes)
            body = self.status_ax.text(0.025, top - 0.052, "", va="top", fontsize=11.0,
                                       color=TEXT, linespacing=1.22, transform=self.status_ax.transAxes)
            self.status_cards.append((heading, body, panel))
            top = bottom
        self.status = self.status_cards[0][1]
        self.security_panel = SecurityPanel(self.fig, usable, self._select_alarm, rules_by_incident=rules_by_incident,
                                           on_incident=self._move_incident,
                                           levels={n: a.get("level") for n, a in model.graph.nodes(data=True)})
        self.status_ax.set_visible(False)
        self.security_button = Button(self.fig.add_axes([.640, .913, .168, .034]), "Тревоги и атаки",
                                      color=SELECTED, hovercolor=SURFACE)
        self.metrics_button = Button(self.fig.add_axes([.817, .913, .168, .034]), "Показатели сети",
                                     color=PANEL, hovercolor=SELECTED)
        for tab in (self.security_button, self.metrics_button):
            tab.label.set_color(TEXT)
            tab.label.set_fontsize(11)
        self.security_button.on_clicked(lambda _: self._show_panel(True))
        self.metrics_button.on_clicked(lambda _: self._show_panel(False))
        self.help_text = self.help_ax.text(
            0.0, 1.0,
            "КАК ЧИТАТЬ И УПРАВЛЯТЬ\n"
            "Точки — выборка обычных потоков. Контур — узел наблюдения.\n"
            "Пунктир со стрелкой — предполагаемый путь по показаниям портов.\n"
            "Цвет линии — услуга, толщина — предложенный объём за шаг.\n"
            "← / → — шаг · пробел — пуск или пауза · Home / End — начало / конец.\n"
            "PgUp / PgDn — эпизоды · наведение — показатели выбранного шага.",
            transform=self.help_ax.transAxes, va="top", fontsize=9.2, color=TEXT,
            linespacing=1.12, bbox=panel_style,
        )
        self.hover_note = self.ax.annotate(
            "", xy=(0, 0), xytext=(12, 12), textcoords="offset points",
            color=TEXT, fontsize=8.5, zorder=30,
            bbox={"boxstyle": "round,pad=0.45", "fc": PANEL, "ec": BLUE, "alpha": 0.97},
            arrowprops={"arrowstyle": "->", "color": BLUE},
        )
        self.hover_note.set_visible(False)
        # Карточка доступна для каждого отображаемого узла, включая опорные
        # географические точки L8.  Это сохраняет правило интерфейса:
        # если объект виден, его смысл можно узнать наведением.
        self.hover_nodes = list(model.graph.nodes)
        self.hover_positions = np.array([self.pos[node] for node in self.hover_nodes])
        self.fig.canvas.mpl_connect("motion_notify_event", self._on_hover)
        self.fig.canvas.mpl_connect("key_press_event", self._on_key)

        slider_ax = self.fig.add_axes([0.18, 0.045, 0.29, 0.027])
        self.slider = Slider(
            slider_ax, "Шаг", 0, max(1, len(usable) - 1), valinit=0, valstep=1,
            valfmt="%d", color=BLUE, initcolor="none"
        )
        self.slider.label.set_color(TEXT)
        self.slider.valtext.set_color(TEXT)
        tick_count = min(len(usable), 11)
        step_ticks = sorted({int(round(value)) for value in np.linspace(0, len(usable) - 1, tick_count)})
        slider_ax.set_xticks(step_ticks)
        slider_ax.set_xticklabels(
            [str(usable[value].get("step_index", value)) for value in step_ticks],
            color=MUTED,
            fontsize=7,
        )
        slider_ax.tick_params(axis="x", length=2, pad=3, colors=MUTED)
        self.slider.on_changed(self._select_step)
        self.slider.drawon = False  # Ползунок и выбранный снимок выводятся одним кадром.
        self.slider.track.set_facecolor(BORDER)
        self.playback_status = self.fig.text(
            0.16, 0.090, "", ha="left", va="center",
            color=TEXT, fontsize=10.5, fontweight="bold",
        )
        self.previous_button = Button(self.fig.add_axes([0.022, 0.027, 0.06, 0.055]), "← Назад", color=PANEL, hovercolor=SELECTED)
        self.next_button = Button(self.fig.add_axes([0.086, 0.027, 0.06, 0.055]), "Вперёд →", color=PANEL, hovercolor=SELECTED)
        for step_button, direction in ((self.previous_button, -1), (self.next_button, 1)):
            step_button.label.set_color(TEXT)
            step_button.on_clicked(lambda event, shift=direction: self._move_step(shift))
        button_ax = self.fig.add_axes([0.505, 0.027, 0.110, 0.055])
        self.button = Button(button_ax, "▶  Продолжить", color=SELECTED, hovercolor=SURFACE)
        self.button.label.set_color(TEXT)
        self.button.label.set_fontweight("bold")
        self.button.on_clicked(self._toggle_pause)
        canvas = self.fig.canvas
        self.timer = canvas.new_timer(interval=40)
        self.timer.add_callback(self._update)
        canvas.mpl_connect("close_event", lambda _: self.timer.stop())
        self._map_background = None
        self._moving_artists = (self.particle_glow, self.particles, self.attack_routes, self.selected_routes,
                                self.warning_targets, self.attack_targets, self.attack_sources,
                                self.selected_target, self.hover_note)
        for artist in self._moving_artists:
            artist.set_animated(canvas.supports_blit)
        canvas.mpl_connect("draw_event", self._remember_map)
        self._set_playback_style()
        self._render_step()

    def show(self) -> None:
        manager = plt.get_current_fig_manager()
        try:
            manager.window.state("zoomed")
        except (AttributeError, RuntimeError):
            pass
        plt.show()

    def _show_panel(self, security: bool) -> None:
        self.security_panel.set_visible(security)
        self.status_ax.set_visible(not security)
        for tab, selected in ((self.security_button, security), (self.metrics_button, not security)):
            tab.color = SELECTED if selected else PANEL
            tab.ax.set_facecolor(tab.color)
            tab.label.set_fontweight("bold" if selected else "normal")
        self.fig.canvas.draw_idle()

    def _select_alarm(self) -> None:
        """Выбор меняет только выделение наблюдений на карте."""
        self._render_attack_context()
        self.fig.canvas.draw_idle()

    def _render_attack_context(self) -> None:
        segments, colors = [], []
        for alarm in self.security_panel.data.get("alarms", []):
            if alarm["phase"] != "active" or alarm.get("source_confirmed") is False:
                continue
            for route in alarm["routes"]:
                for source, target in zip(route, route[1:]):
                    if source in self.pos and target in self.pos and self.model.graph.has_edge(source, target):
                        segments.append([self.pos[source], self.pos[target]])
                        colors.append(alarm["color"])
        self.attack_routes.set_segments(segments)
        self.attack_routes.set_colors(colors)
        alarm = self.security_panel.selected
        selected = []
        if alarm:
            for route in alarm["routes"]:
                for source, target in zip(route, route[1:]):
                    if source in self.pos and target in self.pos and self.model.graph.has_edge(source, target):
                        selected.append([self.pos[source], self.pos[target]])
        self.selected_routes.set_segments(selected)
        self.selected_routes.set_colors(alarm["color"] if alarm else TEXT)
        hypothesis = alarm and alarm.get("source_confirmed") is False
        self.selected_routes.set_linestyles("solid" if alarm and alarm["phase"] == "active" and not hypothesis else "dashed")
        for arrow in self.route_arrows:
            arrow.remove()
        self.route_arrows = []
        final_edges = list(dict.fromkeys(tuple(route[-2:]) for route in alarm["routes"] if len(route) >= 2)) if alarm else []
        for source, target in final_edges[:12]:
            if source not in self.pos or target not in self.pos or not self.model.graph.has_edge(source, target):
                continue
            start, end = np.asarray(self.pos[source]), np.asarray(self.pos[target])
            arrow = FancyArrowPatch(start + .50 * (end - start), start + .78 * (end - start),
                                    arrowstyle="-|>", mutation_scale=19, linewidth=1.4,
                                    color=alarm["color"], zorder=13)
            arrow.set_animated(self.fig.canvas.supports_blit)
            self.ax.add_patch(arrow)
            self.route_arrows.append(arrow)
        sources = [self.pos[n] for n in alarm["source_ids"] if n in self.pos] if alarm else []
        self.attack_sources.set_offsets(np.asarray(sources) if sources else np.empty((0, 2)))
        self.attack_sources.set_edgecolors(alarm["color"] if alarm else TEXT)
        self.attack_sources.set_linestyle("dashed" if hypothesis else "solid")
        target = self.pos.get(alarm["target_id"]) if alarm else None
        self.selected_target.set_offsets(np.asarray([target]) if target else np.empty((0, 2)))
        self.selected_target.set_edgecolors(alarm["color"] if alarm else TEXT)
        self.selected_target.set_linestyle("solid" if alarm and alarm["phase"] == "active" else "dashed")
        if alarm:
            prefix = "Ранее наблюдалось" if alarm["phase"] == "history" else alarm["phase_label"]
            self.attack_location.set_text(f"{prefix} · {alarm['target_id']}\n{alarm['kind_label']}")
            self.attack_location.set_color(alarm["color"])
        else:
            self.attack_location.set_text("Наблюдаемых атак нет")
            self.attack_location.set_color(GREEN)

    def _on_hover(self, event) -> None:
        if event.inaxes is not self.ax or event.x is None or event.y is None:
            if self.hover_note.get_visible():
                self.hover_note.set_visible(False)
                self.fig.canvas.draw_idle()
            return
        display_points = self.ax.transData.transform(self.hover_positions)
        distances = np.hypot(display_points[:, 0] - event.x, display_points[:, 1] - event.y)
        nearest_index = int(np.argmin(distances))
        if distances[nearest_index] > 13.0:
            if self.hover_note.get_visible():
                self.hover_note.set_visible(False)
                self.fig.canvas.draw_idle()
            return
        node_id = self.hover_nodes[nearest_index]
        if self.hover_note.get_visible() and self.hover_note.xy == self.pos[node_id]:
            return
        self.hover_note.xy = self.pos[node_id]
        right_half = event.x > (self.ax.bbox.x0 + self.ax.bbox.x1) / 2.0
        upper_half = event.y > (self.ax.bbox.y0 + self.ax.bbox.y1) / 2.0
        self.hover_note.set_position((-12 if right_half else 12, -12 if upper_half else 12))
        self.hover_note.set_ha("right" if right_half else "left")
        self.hover_note.set_va("top" if upper_half else "bottom")
        self.hover_note.set_text(_node_hover_text(self.model, node_id, self.snapshots[self.step_index]))
        self.hover_note.set_visible(True)
        self.fig.canvas.draw_idle()

    def _select_step(self, value: float) -> None:
        if self._syncing_slider:
            return
        index = max(0, min(len(self.snapshots) - 1, int(value)))
        if self.paused and index == self.step_index:
            return
        self.step_index = index
        self.frame_in_step = 0
        self.paused = True
        self.timer.stop()
        self.hover_note.set_visible(False)
        self._set_playback_style()
        self._render_step()
        self._sync_slider()
        self.fig.canvas.draw_idle()

    def _move_step(self, direction: int) -> None:
        """Выбрать соседний сохранённый снимок и остановить воспроизведение."""
        self._select_step(self.step_index + direction)

    def _move_incident(self, direction):
        """Перейти на шаг сигнала, включая соседние эпизоды одного шага."""
        panel = self.security_panel
        candidates = self.incidents if direction > 0 else reversed(self.incidents)
        same = [key for index, key in self.incidents if index == self.step_index]
        for index, key in candidates:
            if index == self.step_index and panel.selected_key in same:
                if direction * (same.index(key) - same.index(panel.selected_key)) <= 0:
                    continue
            elif direction * (index - self.step_index) <= 0:
                continue
            panel.selected_key = key
            panel.manual_selection = True
            if index == self.step_index and self.paused:
                panel.update(index)
                self._select_alarm()
            else:
                self._select_step(index)
            return

    def _on_key(self, event) -> None:
        if event.key in {"right", "left"}:
            self._move_step(1 if event.key == "right" else -1)
        elif event.key in {" ", "space"}:
            self._toggle_pause(event)
        elif event.key in {"home", "end"}:
            self._select_step(0 if event.key == "home" else len(self.snapshots) - 1)
        elif event.key in {"pageup", "pagedown"}:
            self._move_incident(1 if event.key == "pagedown" else -1)

    def _toggle_pause(self, _event) -> None:
        restarted = False
        if self.paused and self.step_index == len(self.snapshots) - 1 and self.frame_in_step >= self.frames_per_step:
            self.step_index = 0
            self.frame_in_step = 0
            self.hover_note.set_visible(False)
            restarted = True
            self._sync_slider()
        self.paused = not self.paused
        self._set_playback_style()
        if restarted:
            self._render_step()
        if self.paused:
            self.timer.stop()
        else:
            self.timer.start()
        self.fig.canvas.draw_idle()

    def _update(self, _frame_number=None):
        if self.paused:
            return
        previous = self.step_index
        self.step_index, self.frame_in_step, finished = _advance_playback(
            step_index=previous, frame_in_step=self.frame_in_step,
            final_step=len(self.snapshots) - 1, frames_per_step=self.frames_per_step,
        )
        if finished:
            self.paused = True
            self.timer.stop()
            self._set_playback_style(finished=True)
        if self.step_index != previous:
            self.hover_note.set_visible(False)
            self._sync_slider()
            self._set_playback_style()
            self._render_step()
        else:
            self._move_particles()
        canvas = self.fig.canvas
        if finished or self._map_background is None or self.fig.stale:
            canvas.draw_idle()
        else:
            canvas.restore_region(self._map_background)
            self._draw_moving_layer()
            canvas.blit(self.ax.bbox)

    def _remember_map(self, event):
        canvas = event.canvas
        if canvas.is_saving() or not canvas.supports_blit:
            self._map_background = None
            return
        self._map_background = canvas.copy_from_bbox(self.ax.bbox)
        self._draw_moving_layer()

    def _draw_moving_layer(self):
        for artist in sorted((*self._moving_artists, *self.route_arrows), key=lambda item: item.get_zorder()):
            if artist.get_visible():
                self.ax.draw_artist(artist)

    def _sync_slider(self) -> None:
        self._syncing_slider = True
        try:
            if self.slider.val != self.step_index:
                self.slider.set_val(self.step_index)
            self.slider.valtext.set_text(str(self.snapshots[self.step_index].get("step_index", self.step_index)))
        finally:
            self._syncing_slider = False

    def _set_playback_style(self, *, finished: bool = False) -> None:
        snapshot = self.snapshots[self.step_index]
        actual_step = int(snapshot.get("step_index", self.step_index))
        self.slider.valtext.set_text(str(actual_step))
        final_actual_step = int(
            self.snapshots[-1].get("step_index", len(self.snapshots) - 1)
        )
        prefix = (
            f"Шаг {actual_step} из {final_actual_step} · "
            f"t = {snapshot.get('time_seconds', 0)} с"
        )
        if finished:
            self.button.label.set_text("↻  Повторить")
            self.playback_status.set_text(f"{prefix} · ЗАВЕРШЕНО")
            self.playback_status.set_color(GREEN)
            self.slider.poly.set_facecolor(GREEN)
        elif self.paused:
            self.button.label.set_text("▶  Пуск" if self.step_index == self.frame_in_step == 0 else "▶  Продолжить")
            self.playback_status.set_text(f"{prefix} · ПАУЗА")
            self.playback_status.set_color(BLUE)
            self.slider.poly.set_facecolor(BLUE)
        else:
            self.button.label.set_text("Ⅱ  Пауза")
            self.playback_status.set_text(f"{prefix} · ВОСПРОИЗВЕДЕНИЕ")
            self.playback_status.set_color(GREEN)
            self.slider.poly.set_facecolor(GREEN)

    @staticmethod
    def _map_flows(snapshot):
        flows = snapshot.get("traffic", {}).get("flows", [])
        if "incident_forecast" in snapshot:
            return [flow for flow in flows if not flow.get("is_attack_traffic")]
        return flows

    def _render_step(self):
        self._map_background = None
        snapshot = self.snapshots[self.step_index]
        flows = self._map_flows(snapshot)
        loads = self.edge_loads[self.step_index]
        self.security_panel.update(self.step_index)
        self._render_attack_context()
        segments, colors, widths = [], [], []
        for key, load in loads.items():
            if key not in self.edge_segments:
                continue
            dominant = load["applications"].most_common(1)[0][0]
            segments.append(self.edge_segments[key])
            colors.append(RED if str(dominant).startswith("ATTACK_") else FLOW_COLORS.get(dominant, AMBER))
            widths.append(0.8 + 5.2 * np.sqrt(load["wire_bytes"] / self.peak_bytes[self.step_index]))
        self.flow_lines.set_segments(segments)
        self.flow_lines.set_colors(colors)
        self.flow_lines.set_linewidths(widths)

        # Один набор маршрутов на снимок: точка движется по своему потоку до смены шага.
        selected = [flow for flow in _spread_sample(flows, self.particles_per_frame, self.step_index)
                    if all(node in self.pos for node in flow["route"])]
        self._particle_routes = [flow["route"] for flow in selected]
        colors = [RED if flow.get("is_attack_traffic") else FLOW_COLORS.get(flow.get("application"), AMBER)
                  for flow in selected]
        sizes = [46.0 if flow.get("is_attack_traffic") else 23.0 if flow.get("transport") == "TCP" else 17.0
                 for flow in selected]
        self.particles.set_color(colors)
        self.particles.set_sizes(sizes)
        self.particle_glow.set_color(colors)
        self.particle_glow.set_sizes([size * 3.0 for size in sizes])
        current_alarms = [alarm for alarm in self.security_panel.data["alarms"]
                          if alarm["phase"] == "active" and alarm["target_id"] in self.pos]
        target_nodes = [alarm["target_id"] for alarm in current_alarms]
        self.attack_targets.set_offsets(
            np.asarray([self.pos[node] for node in target_nodes]) if target_nodes else np.empty((0, 2))
        )
        self.attack_targets.set_sizes([360.0])
        self.attack_targets.set_edgecolors([alarm["color"] for alarm in current_alarms])
        incident = snapshot.get("incident_forecast", {})
        warning_nodes = [node for node in incident.get("target_ids", []) if node in self.pos
                         and incident.get("status") == "issued"]
        self.warning_targets.set_offsets(
            np.asarray([self.pos[node] for node in warning_nodes]) if warning_nodes else np.empty((0, 2))
        )
        self.warning_targets.set_sizes([430.0])
        for section, (heading, body, panel) in zip(
                _interactive_status_sections(snapshot, flows, loads, self.paused, self.model), self.status_cards):
            heading.set_text(section["title"])
            heading.set_color(section["color"])
            body.set_text("\n".join(textwrap.fill(line, width=57) for line in section["lines"]))
            panel.set_edgecolor(section["color"])
        self._move_particles()

    def _move_particles(self):
        step = self.snapshots[self.step_index].get("step_index", self.step_index)
        points = []
        for offset, route in enumerate(self._particle_routes):
            progress = _particle_progress(step_index=step, frame=self.frame_in_step, offset=offset,
                                          particle_count=len(self._particle_routes), paused=self.paused,
                                          frames_per_step=self.frames_per_step)
            points.append(_point_on_route(route, self.pos, progress))
        positions = np.asarray(points, dtype=float).reshape(-1, 2)
        self.particles.set_offsets(positions)
        self.particle_glow.set_offsets(positions)


def show_service_flow_window(model, snapshots: list[dict[str, Any]], *, rules_by_incident=None) -> None:
    create_service_flow_window(model, snapshots, rules_by_incident=rules_by_incident).show()


def draw_security_dashboard(model, snapshots: list[dict[str, Any]], path: Path) -> None:
    """Сохранить обзор шага с наибольшей готовой срочностью за прогон.

    Это выбор иллюстрации после расчёта, а не вход прогнозатора. При равной
    срочности предпочитается наблюдаемое воздействие, затем более ранний шаг.
    Обычное интерактивное окно по-прежнему открывается на t0.
    Без пакетных снимков удаляется только прежний файл этого обзора.
    """
    if not snapshots:
        path.unlink(missing_ok=True)
        return
    index = peak_security_step(snapshots)
    snapshot = snapshots[index]
    dashboard = build_security_dashboard(snapshots, index)

    # Координаты в типографских пунктах; высота зависит от числа строк.
    width = 792
    fig = plt.figure(facecolor=chart_style.BACKGROUND)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_axis_off()
    ax.set_xlim(0, width)

    _dashboard_text(ax, 24, 22, "Безопасность сети", 26, bold=True)
    step = snapshot.get("step_index", index)
    time = snapshot.get("time_seconds")
    when = f"Шаг {step}" + (f"  ·  {time:g} с от начала прогона" if time is not None else "")
    _dashboard_text(ax, 24, 65, when, 13, color=chart_style.MUTED)
    _dashboard_text(ax, 768, 26, "Максимальный уровень срочности за прогон", 11, color=chart_style.MUTED, align="right")
    severity = dashboard["severity_label"] if dashboard["severity_available"] else "Нет данных о срочности"
    severity_color = {"critical": chart_style.RED, "high": chart_style.AMBER,
                      "warning": chart_style.AMBER, "watch": chart_style.BLUE}.get(dashboard["severity"], chart_style.MUTED)
    _dashboard_text(ax, 768, 48, severity, 19, color=severity_color, bold=True, align="right")
    ax.hlines(103, 24, 768, colors=chart_style.BORDER)

    attacks = snapshot.get("attacks", {})
    current = [alarm for alarm in dashboard["alarms"]
               if alarm["phase"] != "history" or alarm.get("issued_step") == step]
    current.sort(key=lambda alarm: alarm["phase"] != "active")
    observations_end = _draw_security_observations(ax, current, attacks)
    quality_end = _draw_security_quality(ax, attacks.get("sla_restoration", {}).get("tiers", []))
    divider = max(observations_end, quality_end) + 10
    ax.hlines(divider, 24, 768, colors=chart_style.BORDER)
    y = _dashboard_text(ax, 24, divider + 21, "Первое действие оператора по сети", 17, bold=True)
    recommendation = dashboard["recommendation"]
    steps = recommendation.get("steps_ru", [])
    action = recommendation.get("primary_action_ru") or (steps[0] if steps else "Рекомендация не сохранена")
    height = _dashboard_text(ax, 24, y + 10, action, 15, wrap=79) + 22
    ax.set_ylim(height, 0)
    fig.set_size_inches(width / 72, height / 72)
    save_figure(fig, path, dpi=135)


def _dashboard_text(ax, x, y, value, size, *, color=chart_style.TEXT, bold=False, wrap=0, align="left"):
    value = textwrap.fill(value, width=wrap) if wrap else value
    ax.text(x, y, value, fontsize=size, color=color, fontweight="bold" if bold else "normal",
            va="top", ha=align, linespacing=1.25)
    return y + (1 + value.count("\n")) * size * 1.48


def _draw_security_observations(ax, current, attacks):
    _dashboard_text(ax, 24, 125, "Наблюдения", 17, bold=True)
    y = 163
    for alarm in current[:2]:
        y = _dashboard_text(ax, 24, y, f"{alarm['phase_label']}  ·  {alarm['target_id']}", 11,
                            color=chart_style.MUTED, wrap=50)
        y = _dashboard_text(ax, 24, y + 2, alarm["kind_label"], 15, bold=True, wrap=34)
        routes = alarm["routes"]
        if routes:
            label = "Путь по гипотезе · " if alarm.get("source_confirmed") is False else "Маршрут · "
            y = _dashboard_text(ax, 24, y + 2, label + " → ".join(routes[0]), 11, color=chart_style.BLUE, wrap=50)
        elif alarm["evidence_lines"]:
            y = _dashboard_text(ax, 24, y + 2, alarm["evidence_lines"][0], 11, color=chart_style.MUTED, wrap=50)
        y += 13
    if len(current) > 2:
        y = _dashboard_text(ax, 24, y, f"Другие наблюдения на шаге: {len(current) - 2}", 11, color=chart_style.MUTED)

    if not current:
        observed = "events" in attacks
        if attacks.get("active"):
            empty = "Есть сигнал. Подробности не сохранены."
        else:
            empty = "Признаков угрозы нет" if observed else "Наблюдения не сохранены"
        y = _dashboard_text(ax, 24, y, empty, 14, wrap=35)
    return y


def _draw_security_quality(ax, tier_rows):
    _dashboard_text(ax, 435, 125, "Качество услуг по всей сети", 17, bold=True)
    tiers = {t.get("sla_grade"): t for t in tier_rows}
    if not tiers:
        return _dashboard_text(ax, 435, 163, "Нет данных о качестве", 14)
    y = _dashboard_text(ax, 435, 163, "Сколько потоков выполнили требования", 11, color=chart_style.MUTED) + 9
    for grade, label in (("gold", "Золотой"), ("silver", "Серебряный"), ("bronze", "Бронзовый")):
        tier = tiers.get(grade, {})
        total = tier.get("flow_count")
        compliant = tier.get("sla_compliant_flow_count")
        count = "нет потоков" if total == 0 else "нет данных"
        if total and compliant is not None:
            count = f"{compliant} из {total}"
            ax.hlines(y + 19, 435, 768, colors=chart_style.BORDER, linewidth=3)
            ax.hlines(y + 19, 435, 435 + 333 * compliant / total, colors=chart_style.BLUE, linewidth=3)
        _dashboard_text(ax, 435, y, label, 12)
        _dashboard_text(ax, 768, y, count, 12, align="right")
        y += 36
    return y


def create_service_flow_window(model, snapshots: list[dict[str, Any]], *, rules_by_incident=None) -> ServiceFlowWindow:
    """Создать окно без запуска блокирующего цикла Matplotlib.

    Это позволяет сначала создать окно сети и окно диагностики, а затем показать
    их одновременно одним общим циклом обработки событий.
    """
    ensure_interactive_backend()
    return ServiceFlowWindow(model, snapshots, rules_by_incident=rules_by_incident)


def show_visualization_windows(*windows: Any) -> None:
    """Показать одно или несколько заранее созданных окон одновременно."""
    for window in windows:
        manager = getattr(getattr(window, "fig", None), "canvas", None)
        manager = getattr(manager, "manager", None)
        try:
            manager.window.state("zoomed")
        except (AttributeError, RuntimeError):
            pass
    plt.show()


def ensure_interactive_backend() -> None:
    if plt.get_backend().lower() != "agg":
        return
    try:
        plt.switch_backend("TkAgg")
    except ImportError as exc:
        raise RuntimeError(
            "Не удалось открыть окно: Matplotlib использует неинтерактивный режим Agg, а Tkinter недоступен. "
            "Установите Python с компонентом Tcl/Tk или выберите интерактивный режим Matplotlib."
        ) from exc


def _draw_topology(ax, graph, pos, *, loads=None, max_bytes: int = 1) -> None:
    # Сотни линий последней мили имеют один стиль и рисуются одной коллекцией.
    segments = defaultdict(list)
    for source, target, edge_attrs in graph.edges(data=True):
        load = None if loads is None else loads.get(frozenset((source, target)))
        standby = bool(edge_attrs.get("standby"))
        endpoint_attrs = (graph.nodes[source], graph.nodes[target])
        subscriber_role = next(
            (
                str(attrs.get("role"))
                for attrs in endpoint_attrs
                if attrs.get("level") == "L1"
            ),
            None,
        )
        if subscriber_role in SUBSCRIBER_STYLES:
            # На сводной карте линия последней мили кодируется типом абонента,
            # а не приложением. Иначе сотни линий создают цветной «ковёр» и
            # скрывают связь конкретного абонента со своей точкой доступа.
            color = SUBSCRIBER_STYLES[subscriber_role]["color"]
            width = 0.60 if load else 0.36
            alpha, zorder = (0.62, 2) if load else (0.30, 1)
        elif load:
            dominant = load["applications"].most_common(1)[0][0]
            color = FLOW_COLORS.get(dominant, AMBER)
            width = 0.8 + 5.2 * np.sqrt(load["wire_bytes"] / max_bytes)
            alpha, zorder = 0.88, 3
        elif loads is None:
            color, width, alpha, zorder = "#758595", 1.05, .65, 1
        else:
            color = "#007181" if standby else MUTED
            width, alpha, zorder = (0.65, 0.32, 2) if standby else (0.48, 0.36, 1)
        # Неактивная резервная связь отличается от исходного пути с трафиком.
        linestyle = ":" if standby else "-"
        segments[color, width, alpha, zorder, linestyle].append((pos[source], pos[target]))

    for (color, width, alpha, zorder, linestyle), edges in segments.items():
        ax.add_collection(LineCollection(
            edges, colors=color, linewidths=width, alpha=alpha, zorder=zorder, linestyles=linestyle,
        ))

    levels: dict[str, list[str]] = {}
    for node_id, attrs in graph.nodes(data=True):
        level = attrs.get("level", "?")
        if level not in {"L1", "L2"} and attrs.get("role") != "service-server":
            levels.setdefault(level, []).append(node_id)
    for level, node_ids in levels.items():
        ax.scatter(
            [pos[node][0] for node in node_ids], [pos[node][1] for node in node_ids],
            s=NODE_SIZES.get(level, 22), c=LEVEL_COLORS.get(level, MUTED),
            edgecolors=BACKGROUND, linewidths=0.35, alpha=0.94, zorder=5,
        )
    for role, marker, size in (
        ("core-router", "o", 58),
        ("aggregation-switch", "s", 62),
        ("radio-access-node", "^", 48),
        ("optical-line-terminal", "v", 48),
    ):
        node_ids = [node for node, attrs in graph.nodes(data=True) if attrs.get("role") == role]
        ax.scatter(
            [pos[node][0] for node in node_ids], [pos[node][1] for node in node_ids],
            s=size * 1.34, c=LEVEL_COLORS["L2"], marker=marker, edgecolors=BACKGROUND,
            linewidths=0.55, alpha=0.98, zorder=6,
        )
    server_nodes = [node for node, attrs in graph.nodes(data=True) if attrs.get("role") == "service-server"]
    ax.scatter(
        [pos[node][0] for node in server_nodes], [pos[node][1] for node in server_nodes],
        s=150, c=PURPLE, marker="D", edgecolors=BACKGROUND,
        linewidths=0.8, alpha=0.98, zorder=6,
    )
    for role, style in SUBSCRIBER_STYLES.items():
        node_ids = [node for node, attrs in graph.nodes(data=True) if attrs.get("role") == role]
        ax.scatter(
            [pos[node][0] for node in node_ids], [pos[node][1] for node in node_ids],
            s=30, c=style["color"], marker=style["marker"], edgecolors=TEXT,
            linewidths=0.35, alpha=0.95, zorder=6,
        )
    protected_nodes = [
        node for node, attrs in graph.nodes(data=True)
        if attrs.get("critical_protection", {}).get("is_critical")
        and attrs.get("role") in {
            "core-router",
            "aggregation-switch",
            "radio-access-node",
            "optical-line-terminal",
            "service-server",
        }
    ]
    ax.scatter(
        [pos[node][0] for node in protected_nodes], [pos[node][1] for node in protected_nodes],
        s=175, facecolors="none", edgecolors=AMBER, linewidths=1.15, alpha=0.9, zorder=7,
    )


def _draw_access_zones(ax, model, pos) -> None:
    """Group subscribers by their aggregation switch without hiding links."""
    for access_node in sorted(
        node for node, attrs in model.graph.nodes(data=True)
        if attrs.get("role") in {"radio-access-node", "optical-line-terminal"}
    ):
        nodes = [
            node for node, attrs in model.graph.nodes(data=True)
            if attrs.get("level") == "L1" and attrs.get("home_access") == access_node
        ]
        if not nodes:
            continue
        xs, ys = [pos[node][0] for node in nodes], [pos[node][1] for node in nodes]
        role = model.graph.nodes[nodes[0]].get("role")
        style = SUBSCRIBER_STYLES[role]
        x0, y0 = min(xs) - 0.18, min(ys) - 0.22
        width, height = max(xs) - min(xs) + 0.36, max(ys) - min(ys) + 0.44
        ax.add_patch(FancyBboxPatch(
            (x0, y0), width, height,
            boxstyle="round,pad=0.04,rounding_size=0.10",
            facecolor=style["color"], edgecolor=style["color"],
            linewidth=0.8, linestyle=(0, (3, 3)), alpha=0.07, zorder=0,
        ))
        access_kind = "М" if role == "mobile-subscriber" else "Ф"
        ax.text(
            x0 + width / 2, y0 - 0.14, f"{access_node} · {access_kind}\n{len(nodes)} абон.",
            ha="center", va="top", fontsize=6.5, color=style["color"], alpha=0.92,
            linespacing=1.15, zorder=8,
        )


def _draw_labels(ax, graph, pos, *, compact=False, interactive=False) -> None:
    for node_id, attrs in graph.nodes(data=True):
        level = attrs.get("level")
        if level not in {"L0", "L2", "L7"}:
            continue
        x, y = pos[node_id]
        label = node_id
        if attrs.get("role") == "service-server":
            label = node_id.replace("SRV_", "СЕРВЕР ")
        elif level == "L0":
            label = SERVICE_DISPLAY_NAMES.get(attrs.get("label"), attrs.get("label", node_id)).upper()
            if compact:
                label = textwrap.fill(label, width=14, break_long_words=False)
        elif level == "L7":
            label = "Арбитр"
        # При перемотке не строим заново векторные контуры каждой буквы.
        background = ({"bbox": {"facecolor": BACKGROUND, "edgecolor": "none", "pad": .3, "alpha": .85}}
                      if interactive else {"path_effects": [withStroke(linewidth=2.2, foreground=BACKGROUND)]})
        ax.text(
            x, y + (0.65 if compact and level == "L7" else 0.34 if level == "L0" else 0.20), label, ha="center",
            fontsize=8.5, color=TEXT, zorder=9, **background,
        )


def _style_axes(ax, title: str) -> None:
    ax.figure.patch.set_facecolor(BACKGROUND)
    ax.set_facecolor(BACKGROUND)
    ax.set_title(title, color=TEXT, fontsize=16, fontweight="bold", pad=12)
    ax.set_aspect("equal", adjustable="box")
    ax.axis("off")


def _set_topology_view(ax, pos: dict[str, tuple[float, float]]) -> None:
    """Zoom to real topology bounds so legends and panels do not steal the graph area."""
    if not pos:
        return
    xs = [point[0] for point in pos.values()]
    ys = [point[1] for point in pos.values()]
    width = max(xs) - min(xs)
    height = max(ys) - min(ys)
    ax.set_xlim(min(xs) - max(width * 0.035, 0.55), max(xs) + max(width * 0.035, 0.55))
    ax.set_ylim(min(ys) - max(height * 0.10, 0.80), max(ys) + max(height * 0.08, 0.65))


def _draw_legend(ax, *, static=False, compact=False, dashboard=False, applications=None,
                 topology_only=False) -> None:
    flow_labels = FLOW_SHORT_LABELS
    flow_handles = [Line2D([0], [0], color=color, lw=3, label=flow_labels[name]) for name, color in FLOW_COLORS.items() if applications is None or name in applications]
    subscriber_handles = []
    for style in SUBSCRIBER_STYLES.values():
        subscriber_handles.append(Line2D(
            [0], [0], marker=style["marker"], color="none", markerfacecolor=style["color"],
            markeredgecolor=TEXT, markersize=7, label=style["label"],
        ))
    semantic_handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=LEVEL_COLORS["L0"], markersize=8, label="Сервис L0"),
        Line2D([0], [0], marker="D", color="none", markerfacecolor=PURPLE, markersize=7, label="Физический сервер L0"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=LEVEL_COLORS["L2"], markersize=7, label="C — маршрутизатор ядра"),
        Line2D([0], [0], marker="s", color="none", markerfacecolor=LEVEL_COLORS["L2"], markersize=7, label="A — агрегирующий коммутатор"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=LEVEL_COLORS["L7"], markersize=7, label="АРБ — арбитратор L7"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=LEVEL_COLORS["L8"], markersize=5, label="Опорная точка местности L8"),
        Line2D([0], [0], marker="o", color=AMBER, markerfacecolor="none", markersize=9, label="Критически важный узел золотого класса"),
        Line2D([0], [0], marker="o", color=ATTACK_COLORS["dos"], markerfacecolor="none", markersize=10, label="Цель сетевой атаки"),
        Line2D([0], [0], marker="o", color=ATTACK_COLORS["power_attack"], markerfacecolor="none", markersize=10, label="Цель атаки на питание"),
        Line2D([0], [0], marker="o", color=PURPLE, markerfacecolor="none", markersize=10, label="Узел наблюдения при выдаче прогноза"),
        Line2D([0], [0], color="#007181", lw=1.5, linestyle=":", label="Точки — резервная связь L2 без трафика"),
        Line2D([0], [0], color=MUTED, lw=0.7, label="Линия абонента: цвет M/Ф"),
        Line2D([0], [0], color="#758595", lw=0.7, alpha=0.7, label="Связь без трафика"),
    ]
    semantic_handles.extend([
        Line2D([0], [0], marker="^", color="none", markerfacecolor=LEVEL_COLORS["L2"], markersize=7, label="RAN — узел радиодоступа"),
        Line2D([0], [0], marker="v", color="none", markerfacecolor=LEVEL_COLORS["L2"], markersize=7, label="OLT — узел оптического доступа"),
    ])
    if static:
        # Только обозначения, которые действительно видны на этом рисунке.
        if topology_only:
            handles = [*semantic_handles[:5], semantic_handles[6], *semantic_handles[-2:]]
        else:
            handles = [*flow_handles, *subscriber_handles, *semantic_handles[:7], *semantic_handles[10:]]
        legend_options = {"loc": "lower left", "bbox_to_anchor": (1.018, .015), "ncol": 1}
    elif compact:
        handles = [
            *flow_handles[:6], *subscriber_handles,
            Line2D([0], [0], color=RED, lw=3, linestyle="--"), semantic_handles[7], semantic_handles[9], semantic_handles[10],
        ]
        for handle, label in zip(handles[-4:], ("Путь по гипотезе", "Узел наблюдения", "Выпущен прогноз", "Резерв без потока")):
            handle.set_label(label)
        legend_options = {"loc": "upper left", "bbox_to_anchor": (0.0, 1.0), "ncol": 2,
                          "columnspacing": 0.9, "handlelength": 1.7, "borderaxespad": 0.0}
        if dashboard:
            legend_options.update(ncol=4, columnspacing=1.2)
    else:
        handles = [*flow_handles, *subscriber_handles, *semantic_handles]
        legend_options = (
        {"loc": "lower left", "bbox_to_anchor": (1.018, 0.015), "ncol": 2, "columnspacing": 1.0}
        if static else {"loc": "lower center", "bbox_to_anchor": (0.5, -0.105), "ncol": 5, "columnspacing": 1.1}
        )
    legend = ax.legend(
        handles=handles, framealpha=0.96, facecolor=PANEL, edgecolor=BORDER,
        labelcolor=TEXT, fontsize=8.2 if static else 8.6 if compact else 7.05,
        title="Узлы и связи" if topology_only else "Условные обозначения" if compact else "Узлы и потоки",
        title_fontsize=10.0 if compact else 8.3, **legend_options,
    )
    legend.get_title().set_color(TEXT)
    legend.set_zorder(20)


def _spread_sample(flows: list[dict[str, Any]], limit: int, frame: int) -> list[dict[str, Any]]:
    flows = [flow for flow in flows if _flow_is_visible(flow)]
    if len(flows) <= limit:
        return flows
    attack_flows = [flow for flow in flows if flow.get("is_attack_traffic")]
    legitimate = [flow for flow in flows if not flow.get("is_attack_traffic")]
    regular_count = min(len(legitimate), max(0, limit - len(attack_flows)))
    return attack_flows[:limit] + [legitimate[(i * len(legitimate) // regular_count + frame) % len(legitimate)]
                                   for i in range(regular_count)]


def _advance_playback(
    *, step_index: int, frame_in_step: int, final_step: int, frames_per_step: int
) -> tuple[int, int, bool]:
    """Advance one animation frame and report whether playback has finished."""
    next_frame = frame_in_step + 1
    if next_frame < frames_per_step:
        return step_index, next_frame, False
    if step_index < final_step:
        return step_index + 1, 0, False
    return final_step, frames_per_step, True


def _particle_progress(
    *,
    step_index: int,
    frame: int,
    offset: int,
    particle_count: int,
    paused: bool,
    frames_per_step: int = 32,
) -> float:
    """Return route progress while preserving the semantics of the t0 snapshot."""
    phase = min(1.0, max(0.0, frame / max(frames_per_step, 1)))
    if step_index == 0:
        return 0.0 if paused else phase
    spacing = offset / max(1, particle_count)
    return (phase + spacing) % 1.0


def _point_on_route(route: list[str], pos: dict[str, tuple[float, float]], progress: float) -> tuple[float, float] | None:
    if any(node not in pos for node in route):
        return None
    points = [pos[node] for node in route if node in pos]
    if len(points) < 2:
        return None
    lengths = [float(np.hypot(x2 - x1, y2 - y1)) for (x1, y1), (x2, y2) in zip(points, points[1:])]
    total = sum(lengths)
    if total <= 0:
        return points[0]
    distance = progress * total
    for (x1, y1), (x2, y2), length in zip(points, points[1:], lengths):
        if distance <= length:
            ratio = distance / max(length, 1e-12)
            return (x1 + ratio * (x2 - x1), y1 + ratio * (y2 - y1))
        distance -= length
    return points[-1]
