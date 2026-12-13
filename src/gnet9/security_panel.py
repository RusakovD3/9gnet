"""Правая панель наблюдений: список тревог, цепочка атаки и советы человеку."""

from __future__ import annotations

import textwrap

from matplotlib.patches import FancyBboxPatch, Rectangle

from .plot_style import AMBER, BLUE, BORDER, GREEN, MUTED, PANEL, PURPLE, RED, SELECTED, SURFACE, TEXT
from .security_dashboard import SecurityTimeline, metric_value


class SecurityPanel:
    """Показывает сохранённые решения; выбор строки связывает панель с картой."""

    PAGE_SIZE = 4

    def __init__(self, fig, snapshots, on_selection, *, rules_by_incident=None, on_incident=None, levels=None):
        self.fig = fig
        self.snapshots = snapshots
        self.timeline = SecurityTimeline(snapshots)
        self.on_incident = on_incident
        self.levels = levels or {}
        self.rules_by_incident = rules_by_incident or {}
        self.on_selection = on_selection
        self.selected_key = None
        self.page = 0
        self.recommendation_offset = 0
        self.evidence_offset = 0
        self.manual_selection = False
        self.data = {}
        self.visible_alarms = []
        self.axes = {
            "summary": fig.add_axes([.640, .853, .345, .047]),
            "alarms": fig.add_axes([.640, .675, .345, .173]),
            "chain": fig.add_axes([.640, .355, .345, .315]),
            "recommendations": fig.add_axes([.640, .140, .345, .210]),
        }
        for ax in self.axes.values():
            ax.set_axis_off()
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
        self.visible = True
        fig.canvas.mpl_connect("button_press_event", self._click)
        fig.canvas.mpl_connect("scroll_event", self._scroll)
        fig.canvas.mpl_connect("resize_event", self._resize)

    @property
    def selected(self):
        return next((a for a in self.data.get("alarms", []) if a["key"] == self.selected_key), None)

    def set_visible(self, visible):
        opening = visible and not self.visible
        self.visible = visible
        for ax in self.axes.values():
            ax.set_visible(visible)
        if opening:
            self.draw()

    def _resize(self, _event):
        if self.visible and self.data:
            self.draw()
            self.fig.canvas.draw_idle()

    def update(self, step_index):
        self.data = self.timeline.dashboard(step_index)
        alarms = self.data["alarms"]
        selected = self.selected
        if selected is None:
            self.manual_selection = False
        if selected is None or (selected["phase"] == "history" and not self.manual_selection
                                and any(a["phase"] != "history" for a in alarms)):
            self.selected_key = alarms[0]["key"] if alarms else None
            self.page = 0
        self.page = next((i // self.PAGE_SIZE for i, a in enumerate(alarms) if a["key"] == self.selected_key), 0)
        self.recommendation_offset = 0
        self.evidence_offset = 0
        if self.visible:
            self.draw()

    def _base(self, name, title, color=TEXT):
        ax = self.axes[name]
        # Не пересоздаём оси, деления и обработчики при перемотке.
        for artist in (*ax.texts, *ax.patches, *ax.lines, *ax.collections):
            artist.remove()
        ax.add_patch(FancyBboxPatch((.006, .012), .988, .976,
                     boxstyle="round,pad=0.005", facecolor=PANEL, edgecolor=BORDER))
        if title:
            ax.text(.025, .95, title, color=color, fontsize=self._font(11.5), fontweight="bold", va="top")
        return ax

    def _font(self, points):
        width, height = self.fig.get_size_inches()
        return points * min(1.15, width / 19.2, height / 10.8)

    def _wrap_width(self, name, fontsize):
        """Ограничить строку доступной шириной панели, включая Full HD."""
        pixels_per_char = self._font(fontsize) * self.fig.dpi / 72 * .65
        return max(30, int(self.axes[name].bbox.width * .90 / pixels_per_char))

    def draw(self):
        self._draw_summary()
        self._draw_alarms()
        self._draw_chain()
        self._draw_recommendations()

    def _draw_summary(self):
        ax = self._base("summary", "")
        level = self.data["severity_label"] if self.data["severity_available"] else "нет оценки"
        ax.text(.025, .5, f"Срочность по сети · {level}", color=self.data["severity_color"],
                fontsize=self._font(10.2), va="center", fontweight="bold")
        for x, label in ((.505, "‹ Эпизод · PgUp"), (.745, "Эпизод · PgDn ›")):
            ax.add_patch(FancyBboxPatch((x, .17), .228, .66, boxstyle="round,pad=.003",
                         facecolor=SURFACE, edgecolor=BORDER))
            ax.text(x + .114, .5, label, fontsize=self._font(9.7), color=BLUE, ha="center", va="center")

    def _draw_alarms(self):
        alarms = self.data["alarms"]
        pages = max(1, (len(alarms) + self.PAGE_SIZE - 1) // self.PAGE_SIZE)
        current = len(alarms) - self.data["history_count"]
        ax = self._base("alarms", f"ТРЕВОГИ: {current} · ИСТОРИЯ: {self.data['history_count']}")
        ax.text(.975, .95, f"‹  {self.page + 1}/{pages}  ›", color=BLUE, fontsize=self._font(11),
                ha="right", va="top")
        self.visible_alarms = alarms[self.page * self.PAGE_SIZE:(self.page + 1) * self.PAGE_SIZE]
        if not alarms:
            ax.text(.04, .61, "Инциденты не обнаружены", color=GREEN, fontsize=self._font(11))
            ax.text(.04, .42, "Продолжайте наблюдение за сетью.", color=MUTED, fontsize=self._font(10))
        for i, alarm in enumerate(self.visible_alarms):
            top = .82 - i * .18
            selected = alarm["key"] == self.selected_key
            ax.add_patch(FancyBboxPatch((.025, top - .155), .95, .151, boxstyle="round,pad=.002",
                         facecolor=SELECTED if selected else PANEL,
                         edgecolor=alarm["color"] if selected else BORDER, linewidth=1.4 if selected else .6))
            ax.plot([.033, .033], [top - .14, top - .015], color=alarm["color"], linewidth=3)
            ax.text(.05, top - .08, alarm["target_id"], color=alarm["color"],
                    fontsize=self._font(10.2), va="center", fontweight="bold")
            ax.text(.235, top - .08, alarm.get("incident_id", ""), color=MUTED,
                    fontsize=self._font(9.5), va="center")
            name = textwrap.shorten(alarm["phase_label"], width=26, placeholder="…")
            ax.text(.41, top - .08, name, color=TEXT, fontsize=self._font(9.6), va="center")
            ids = alarm["mitre_technique_ids"] or alarm["mitre_technique_candidates"]
            ax.text(.95, top - .08, ids[0] if len(ids) == 1 else "", color=alarm["color"],
                    fontsize=self._font(9.3), ha="right", va="center")
        ax.text(.025, .014, "Выберите строку для разбора · колесо / ‹ › для смены страницы",
                color=MUTED, fontsize=self._font(8.7), va="bottom")

    def _draw_chain(self):
        alarm = self.selected
        if not alarm:
            ax = self._base("chain", "НАБЛЮДЕНИЯ И ПРОГНОЗ")
            ax.text(.035, .74, "Выберите тревогу, когда появятся наблюдения.",
                    color=MUTED, fontsize=self._font(10))
            return
        target = alarm["target_id"]
        level = alarm.get("level") or self.levels.get(target)
        title = "  ·  ".join(filter(None, (alarm.get("incident_id"), target, level)))
        ax = self._base("chain", title, alarm["color"])
        issue = alarm.get("issued_time_seconds")
        stamps = f"Сигнал {alarm['first_seen_seconds']:g} с"
        if issue is not None:
            stamps += f"  ·  выпуск {issue:g} с"
        ax.text(.97, .945, stamps, ha="right", va="top", fontsize=self._font(9.8), color=MUTED)
        label = ("Гипотеза · " if issue is not None else "") + alarm["kind_label"]
        if review := alarm.get("latest_review"):
            technique = review["technique_id"] or "техника не определена"
            label = f"Выпуск · {alarm['kind_label']}   /   {review['time_seconds']:g} с · {technique}"
        ax.text(.03, .855, textwrap.shorten(label, width=71, placeholder="…"),
                color=TEXT, fontsize=self._font(10.2), va="top")
        data = alarm.get("telemetry")
        if data:
            self._draw_telemetry(ax, data)
        path = " · ".join(" → ".join(r) for r in alarm["routes"])
        if alarm.get("source_confirmed") is False:
            path = "Гипотеза · " + path
        elif not path:
            path = "Путь не установлен"
        ax.text(.03, .315, textwrap.shorten(path, width=68, placeholder="…"),
                color=alarm["color"], fontsize=self._font(9.7), va="top")
        evidence = self._evidence_lines()
        count = 2 if data else 6
        self.evidence_offset = min(self.evidence_offset, max(0, len(evidence) - count))
        ax.text(.03, .235 if data else .78, "\n".join(evidence[self.evidence_offset:self.evidence_offset + count]),
                color=TEXT, fontsize=self._font(9.5), va="top", linespacing=1.28)
        last = min(len(evidence), self.evidence_offset + count)
        ax.text(.03, .035, f"Наблюдения и этапы {self.evidence_offset + 1}–{last} из {len(evidence)} · колесо / ‹ ›",
                color=MUTED, fontsize=self._font(8.7), va="bottom")
        ax.text(.97, .035, "‹    ›", color=BLUE, fontsize=self._font(12), ha="right", va="bottom")

    def _draw_telemetry(self, ax, data):
        now, unit = data["time_seconds"], data["unit"]
        name = ("Загрузка ресурса цели" if data["metric_id"] == "target_resource_utilization_percent"
                else textwrap.shorten(data["label_ru"], width=36))
        value = metric_value(data["observed_value"], unit)
        state = {False: "порог нарушен", True: "в пределах", None: ""}[data["compliant"]]
        ax.text(.03, .78, name, color=TEXT, fontsize=self._font(10.2), va="top", fontweight="bold")
        ax.text(.97, .78, state, color=RED if data["compliant"] is False else MUTED,
                fontsize=self._font(10.2), va="top", ha="right")
        ax.text(.03, .705, f"Замер · {now:g} с · {value}", color=GREEN if data["observed_value"] is not None else MUTED,
                fontsize=self._font(10.3), fontweight="bold", va="top")
        forecast = data["forecast"]
        if not forecast:
            ax.text(.03, .55, "Нет выпущенного прогноза по этому показателю.", color=MUTED, fontsize=self._font(10))
            return
        prediction = data["predicted_value"]
        pred = metric_value(prediction, unit) if prediction is not None else "—"
        ax.text(.53, .705, f"Прогноз на {now:g} с · {pred}", color=PURPLE,
                fontsize=self._font(10.3), fontweight="bold", va="top")
        pairs = sum(p["observed_value"] is not None and p["predicted_value"] is not None for p in forecast)
        limit = data["issue_threshold"]
        summary = f"Сверено {pairs} из {len(forecast)}"
        if limit is not None:
            summary += f"   ·   порог при выпуске {metric_value(limit, unit)}"
        breach = data["first_forecast_breach_seconds"]
        if breach is not None:
            summary += f"   ·   риск с {breach:g} с"
        ax.text(.03, .624, summary, va="top", fontsize=self._font(9.2), color=MUTED)
        self._draw_comparison(ax, data)

    def _draw_comparison(self, ax, data):
        points = data["forecast"]
        dx = .94 / len(points)
        values = [p[key] for p in points for key in ("predicted_value", "observed_value") if p[key] is not None]
        limit = data["issue_threshold"]
        scale = max([*values, limit or 0]) or 1
        bottom, height = .412, .135
        ax.plot([.03, .97], [bottom, bottom], color=BORDER, lw=.7)
        if limit is not None:
            y = bottom + height * limit / scale
            ax.plot([.03, .97], [y, y], color=AMBER, lw=.9, ls="--")
        for i, point in enumerate(points):
            x = .03 + (i + .5) * dx
            time = point["target_time_seconds"]
            current = (point["target_step"], time) == (data["step_index"], data["time_seconds"])
            if current:
                ax.axvspan(x - dx * .49, x + dx * .49, ymin=.35, ymax=.56, color=SELECTED)
            if point["due"] and point["observed_value"] is None:
                ax.text(x - dx * .15, bottom, "×", color=MUTED, fontsize=self._font(10), ha="center", va="bottom")
            for key, offset, color in (("predicted_value", .15, PURPLE), ("observed_value", -.15, GREEN)):
                value = point[key]
                if value is not None:
                    ax.add_patch(Rectangle((x + dx * (offset - .125), bottom), dx * .25,
                                           height * value / scale, color=color, zorder=2))
            if len(points) <= 12 or i % 2 == 0:
                ax.text(x, .395, f"{time:g} с", color=TEXT if current else MUTED, fontsize=self._font(8.2),
                        ha="center", va="top", fontweight="bold" if current else "normal")

    def _evidence_lines(self):
        alarm = self.selected
        evidence = []
        data = alarm.get("telemetry")
        if alarm.get("source_confirmed") is False:
            evidence.append("Пунктир — направление роста нагрузки. Источник не подтверждён.")
        if data and data["forecast"]:
            unit = data["unit"]
            signal = metric_value(data["detected_value"], unit)
            issue = metric_value(data["issued_value"], unit)
            evidence.append(f"При сигнале {signal} · при выпуске {issue} · × пропуск замера")
        evidence.extend(alarm["evidence_lines"])
        stages = alarm.get("classic_chain", [])
        if stages:
            marks = {"observed": "●", "current": "●", "hypothesis": "◇"}
            evidence += ["Этапы · ○ нет данных   ◇ гипотеза   ● наблюдалось",
                         " → ".join(f"{marks.get(s['status'], '○')} {s['label']}" for s in stages)]
        if data:
            for p in data["forecast"]:
                pred = p["predicted_value"]
                value = metric_value(pred, data["unit"]) if pred is not None else "нет данных"
                fact = metric_value(p["observed_value"], data["unit"]) if p["due"] else "срок не наступил"
                evidence.append(f"{p['target_time_seconds']:g} с · прогноз {value} · замер {fact}")
        return [line for fact in evidence for line in textwrap.wrap(fact, width=self._wrap_width("chain", 9.5))]

    def _recommendation_lines(self):
        rec = self._recommendation()
        actions = list(rec.get("steps_ru", []))
        first = rec.get("primary_action_ru")
        if first and first not in actions:
            actions.insert(0, first)
        steps = [f"{number}. {step}" for number, step in enumerate(actions, 1)]
        if not steps:
            steps.append("Продолжайте наблюдение. План для выбранного сигнала ещё не выпущен.")
        alarm = self.selected
        if alarm and alarm.get("issued_step") is not None:
            steps = [step.replace("сейчас ", "при выпуске ") for step in steps]
            overview = []
            tiers = rec.get("sla_observation", {}).get("tiers", ())
            gold = next((t for t in tiers if t.get("sla_grade") == "gold"), {})
            if gold.get("sla_compliant_flow_count") is not None and gold.get("flow_count"):
                overview.append(f"SLA Gold по сети · {gold['sla_compliant_flow_count']} из {gold['flow_count']}")
                if "dependent_gold_count" in alarm:
                    overview[-1] += (f"  ·  через узел {alarm['dependent_gold_count']} Gold"
                                     f" из {alarm['dependent_flow_count']} потоков")
            order = rec.get("sla_priority_order", ())
            if order:
                overview.append("Очередь проверки · " + " → ".join(g.title() for g in order))
            cost = alarm.get("cost", {})
            if cost.get("total_cost_points") is not None:
                total = f"{cost['total_cost_points']:g}".replace(".", ",")
                price = f"Затраты · {total} усл. ед."
                if all(cost.get(k) is not None for k in ("capex_points", "opex_points_per_second", "horizon_seconds")):
                    price += (f"  ·  CAPEX {cost['capex_points']:g} + OPEX {cost['opex_points_per_second']:g}/с"
                              f" × {cost['horizon_seconds']:g} с").replace(".", ",")
                overview.append(price)
            if rec.get("source_confirmation_required"):
                overview.append("До ограничения доступа подтвердите источник по журналам.")
            if alarm["telemetry"]["forecast"]:
                overview.append("Сверяйте прогноз с замерами. При пропуске запросите данные.")
            steps = [*overview, *steps]
            rules = self.rules_by_incident.get(alarm["incident_id"], [])
            labels = [f"{r['format']} · {r['file']} · {r.get('id', r.get('sid'))}"
                      for r in rules if r["target_id"] == alarm["target_id"]]
            if labels:
                steps.extend(["Правила наблюдения", *dict.fromkeys(labels)])
        width = self._wrap_width("recommendations", 9.7)
        return [line for step in steps for line in textwrap.wrap(step, width=width, subsequent_indent="   ")]

    def _recommendation(self):
        return (self.selected or {}).get("recommendation", self.data["recommendation"])

    def _draw_recommendations(self):
        rec = self._recommendation()
        requires = rec.get("requires_human_action")
        title = "НУЖНО РЕШЕНИЕ ЧЕЛОВЕКА" if requires else "ДЕЙСТВИЯ · НАБЛЮДЕНИЕ"
        issue = (self.selected or {}).get("issued_time_seconds")
        if issue is not None:
            title = f"ПЛАН ОПЕРАТОРА  ·  ВЫПУСК В {issue:g} С"
        ax = self._base("recommendations", title, AMBER if requires else GREEN)
        lines = self._recommendation_lines()
        self.recommendation_offset = min(self.recommendation_offset, max(0, len(lines) - 8))
        visible = lines[self.recommendation_offset:self.recommendation_offset + 8]
        ax.text(.03, .805, "\n".join(visible), fontsize=self._font(9.7), color=TEXT, va="top", linespacing=1.25)
        suffix = f"Строки {self.recommendation_offset + 1}–{min(len(lines), self.recommendation_offset + 8)} из {len(lines)} · колесо / клик ‹ ›"
        ax.text(.03, .05, suffix, color=MUTED, fontsize=self._font(8.5), va="bottom")
        ax.text(.97, .05, "‹    ›", color=BLUE, fontsize=self._font(12), ha="right", va="bottom")

    def _click(self, event):
        if not self.visible or event.xdata is None or event.ydata is None:
            return
        if event.inaxes is self.axes["summary"] and self.on_incident and event.xdata > .5:
            self.on_incident(1 if event.xdata > .74 else -1)
            return
        if event.inaxes is self.axes["alarms"]:
            if event.ydata > .86 and event.xdata > .74:
                self._page(1 if event.xdata > .9 else -1)
                return
            index = int((.82 - event.ydata) / .18)
            if 0 <= index < len(self.visible_alarms) and .10 <= event.ydata <= .82:
                self.selected_key = self.visible_alarms[index]["key"]
                self.manual_selection = True
                self.evidence_offset = 0
                self.recommendation_offset = 0
                self.draw()
                self.on_selection()
            return
        elif event.inaxes is self.axes["chain"] and event.ydata < .10:
            self.evidence_offset = max(0, self.evidence_offset + (2 if event.xdata > .95 else -2))
            self._draw_chain()
        elif event.inaxes is self.axes["recommendations"] and event.ydata < .20:
            self.recommendation_offset = max(0, self.recommendation_offset + (6 if event.xdata > .95 else -6))
            self._draw_recommendations()
        else:
            return
        self.fig.canvas.draw_idle()

    def _page(self, direction):
        last = max(0, (len(self.data["alarms"]) - 1) // self.PAGE_SIZE)
        self.page = min(last, max(0, self.page + direction))
        self._draw_alarms()
        self.fig.canvas.draw_idle()

    def _scroll(self, event):
        if not self.visible:
            return
        direction = -1 if event.button == "up" else 1
        if event.inaxes is self.axes["alarms"]:
            self._page(direction)
        elif event.inaxes is self.axes["recommendations"]:
            self.recommendation_offset = max(0, self.recommendation_offset + 3 * direction)
            self._draw_recommendations()
            self.fig.canvas.draw_idle()
        elif event.inaxes is self.axes["chain"]:
            self.evidence_offset = max(0, self.evidence_offset + direction)
            self._draw_chain()
            self.fig.canvas.draw_idle()
