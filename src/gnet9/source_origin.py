"""Оценка точки входа по направленным счётчикам всей нагрузки на физических линиях."""

from itertools import chain
from math import hypot, sqrt

from .routing import DATA_PLANE_TRANSIT_ROLES, LOGICAL_SERVICE_MEDIUM


def read_port_counts(state):
    """Из снимка берём только пары концов линии и пакеты в двух направлениях."""
    state = state or {}
    if "edges" in state:
        rows = ((edge["source"], edge["target"], edge.get("port_packets")) for edge in state["edges"])
    else:
        ids, pairs = state.get("edge_ids", ()), state.get("edge_port_packets", ())
        if len(ids) != len(pairs):
            return {}
        rows = ((a, b, pair) for (a, b), pair in zip(ids, pairs))
    counters = {}
    external = ((edge["source"], edge["target"], edge.get("port_packets")) for edge in state.get("external_ports", ()))
    for a, b, pair in chain(rows, external):
        if (isinstance(pair, (list, tuple)) and len(pair) == 2
                and all(type(value) is int and value >= 0 for value in pair)):
            counters[a, b], counters[b, a] = pair
    return counters


def _noise(count):
    """Модельный порог в пакетах на окно: при t0=100 нужно превышение более 84,85."""
    return max(32., 6 * sqrt(2 * max(1, count)))


def read_destination_counts(state):
    """Пустая карта означает измеренный ноль; отсутствующая или неполная карта пропускается."""
    partitions = {}
    for row in (state or {}).get("external_ports", ()):
        counts = row.get("rx_packets_by_destination")
        pair = row.get("port_packets")
        if isinstance(pair, (list, tuple)) and len(pair) == 2 and _complete_partition(counts, pair[0]):
            partitions[row["source"], row["target"]] = dict(counts)
    return partitions


def _complete_partition(counts, total):
    return (isinstance(counts, dict)
            and all(isinstance(k, str) and type(n) is int and n >= 0 for k, n in counts.items())
            and sum(counts.values()) == total)


def _target_balance(totals, received, target_ref, internal_rises, seconds):
    """Баланс приростов в пакетах за одинаковые окна. 600 на цели и 240 на WAN за 2 с дают 120 и 180 пак/с."""
    external_noise = _noise(received[0])
    residual_noise = hypot(_noise(target_ref), external_noise)
    estimates = {}
    classes = []
    for name, total, count, inbound in zip(("alarm", "issue"), totals, received[1:], internal_rises):
        outside = count - received[0]
        local = total - outside
        if total <= 0 or outside < -external_noise or local < -residual_noise:
            return "unknown", "Баланс внешнего входа и входа цели противоречив.", {}
        if outside > external_noise and local > residual_noise:
            kind = "mixed"
        elif outside > external_noise and abs(local) <= residual_noise and total > residual_noise:
            kind = "external"
        elif abs(outside) <= external_noise and local > residual_noise:
            kind = "router_local"
        else:
            return "unknown", "Уровень фоновых колебаний не позволяет разделить источники.", {}
        if inbound > 0 and inbound >= 0.5 * (total if kind == "external" else local):
            return "unknown", "Прирост внутренних входов может объяснить локальный остаток.", {}
        outside = min(total, max(0, outside))
        estimates[name] = {"total_pps": total / seconds, "external_pps": outside / seconds,
                           "router_local_pps": (total - outside) / seconds,
                           "external_percent": 100 * outside / total, "router_local_percent": 100 * (total - outside) / total}
        classes.append(kind)
    if classes[0] != classes[1]:
        return "unknown", "Два окна дают разные сочетания источников.", {}
    reason = {"mixed": "В обоих окнах видны внешний поток к цели и дополнительный поток от маршрутизатора.",
              "external": "Прирост на входе цели согласуется с внешним потоком к этому назначению.",
              "router_local": "Прирост начинается на маршрутизаторе. Внешний вход к этой цели остаётся в пределах фона."}
    return classes[1], reason[classes[1]], {"contributions": estimates,
                                            "resolution_pps": {"external": external_noise / seconds,
                                                               "router_local": residual_noise / seconds}}


def _incoming(graph, target):
    for peer, edge in graph[target].items():
        attrs = graph.nodes[peer]
        if edge.get("medium") != LOGICAL_SERVICE_MEDIUM and (
            attrs.get("role") in DATA_PLANE_TRANSIT_ROLES or attrs.get("level") == "L1"
            or attrs.get("role") == "service-server"
        ):
            yield peer


def _consistent_path(ports, windows):
    baseline, alarm, issue = windows
    link = ports[0]["from"], ports[0]["to"]
    totals = [frame[link] - baseline[link] for frame in (alarm, issue)]
    for segment in ports[1:]:
        hop = segment["from"], segment["to"]
        tolerance = _noise(baseline[hop]) + _noise(baseline[link])
        if any(abs(frame[hop] - baseline[hop] - n) > tolerance for frame, n in zip((alarm, issue), totals)):
            return False
    return True


def _estimate_on_path(ports, windows, received, border, peers, seconds):
    if not _consistent_path(ports, windows):
        return "unknown", "Прирост на промежуточной линии не согласуется с входом цели.", {}
    baseline, alarm, issue = windows
    link = ports[0]["from"], ports[0]["to"]
    totals = [frame[link] - baseline[link] for frame in (alarm, issue)]
    internal_rises = [sum(max(0, frame[p, border] - baseline[p, border]) for p in peers) for frame in (alarm, issue)]
    return _target_balance(totals, received, baseline[link], internal_rises, seconds)


def _combine_branches(branches, windows, seconds):
    """Два независимых входа цели. За 2 с 400 от абонента и 600 со стыка дают 500 пак/с."""
    subscriber, border = sorted(branches, key=lambda row: row["origin"] != "subscriber")
    if (subscriber["origin"] != "subscriber" or "contributions" not in border
            or set(subscriber["observed_path"][:-1]).intersection(border["observed_path"][:-1])
            or not _consistent_path(subscriber["ports"][::-1], windows)):
        return None
    last = subscriber["ports"][-1]
    link = last["from"], last["to"]
    baseline, alarm, issue = windows
    estimates = {}
    for name, frame in (("alarm", alarm), ("issue", issue)):
        incoming = (frame[link] - baseline[link]) / seconds
        estimate = dict(border["contributions"][name], subscriber_pps=incoming)
        estimate["total_pps"] += incoming
        for origin in ("subscriber", "external", "router_local"):
            estimate[origin + "_percent"] = 100 * estimate[origin + "_pps"] / estimate["total_pps"]
        estimates[name] = estimate
    return {
        **border, "origin": "mixed", "contributions": estimates,
        "reason_ru": "В обоих окнах видны отдельные ветви от абонента и от пограничного маршрутизатора. "
                     + border["reason_ru"],
        "observed_paths": [border["observed_path"], subscriber["observed_path"]],
        "subscriber_ports": subscriber["ports"],
        "resolution_pps": {**border["resolution_pps"], "subscriber": _noise(baseline[link]) / seconds},
    }


def classify_origin(graph, target, baseline, alarm, issue, seconds, *, ambiguous=False, destination_frames=None):
    """Восстановить цепочку устойчивого прироста от обнаруженной цели к входу сети."""
    return _trace(graph, target, (baseline, alarm, issue), seconds, ambiguous, destination_frames)


def _trace(graph, target, windows, seconds, ambiguous, destination_frames, first_hop=None):
    baseline, alarm, issue = windows
    path = [target]
    ports = []
    boundary_evidence = {}

    def result(origin, reason):
        return {"origin": origin, "reason_ru": reason, "observed_path": path[::-1] if ports else [],
                "ports": ports[::-1], "window_seconds": seconds, "source_confirmed": False, **boundary_evidence}

    def reading(peer, node):
        key = peer, node
        return {"from": peer, "to": node, "t0_pps": baseline[key] / seconds,
                "alarm_pps": alarm[key] / seconds, "issue_pps": issue[key] / seconds,
                "excess_pps": (issue[key] - baseline[key]) / seconds}

    if ambiguous:
        return result("unknown", "Несколько сигналов у цели не позволяют связать нагрузку с одним эпизодом.")
    if target not in graph or not baseline or not alarm or not issue or seconds <= 0:
        return result("unknown", "Нет цели или трёх сопоставимых окон портовой телеметрии.")
    anchor = None
    while True:
        node = path[-1]
        attrs = graph.nodes[node]
        if ports and attrs.get("level") == "L1":
            if not any(graph.nodes[n].get("role") in DATA_PLANE_TRANSIT_ROLES for n in path):
                return result("unknown", "На линии отсутствует датчик сетевого оборудования.")
            return result("subscriber", "Цепочка начинается на линии от абонента к оборудованию доступа.")
        if ports and attrs.get("role") not in DATA_PLANE_TRANSIT_ROLES:
            return result("unknown", "Цепочка начинается у другой конечной системы.")
        candidates = []
        peers = list(_incoming(graph, node))
        external = attrs.get("external_port_id")
        received = None
        monitored_inputs = [*peers, external] if external else peers
        if not ports and first_hop is not None:
            monitored_inputs = [first_hop]
        for peer in monitored_inputs:
            key = peer, node
            if any(key not in counts for counts in windows):
                return result("unknown", "Отсутствуют показания одного из входящих портов.")
            if peer == external and destination_frames is not None:
                if (len(destination_frames) != 3 or
                        any(not _complete_partition(partition.get(key), frame[key])
                            for partition, frame in zip(destination_frames, windows))):
                    return result("unknown", "Отсутствует полная разбивка внешнего входа по назначениям.")
                received = [partition[key].get(target, 0) for partition in destination_frames]
                ref, at_alarm, at_issue = received
                boundary_evidence["external_destination"] = {
                    "target_id": target, "t0_pps": ref / seconds, "alarm_pps": at_alarm / seconds,
                    "issue_pps": at_issue / seconds,
                }
            else:
                ref, at_alarm, at_issue = (frame[key] for frame in windows)
            changes = (at_alarm - ref, at_issue - ref)
            noise = _noise(ref)
            if max(changes) > noise:
                candidates.append((peer, changes, noise))
        if external:
            boundary_evidence.update(external_ingress=reading(external, node),
                                     border_inputs=[reading(p, node) for p in peers])
        if not ports and len(candidates) > 1:
            if len(candidates) == 2 and not external and destination_frames is not None:
                branches = [_trace(graph, target, windows, seconds, False, destination_frames, peer)
                            for peer, _, _ in candidates]
                combined = _combine_branches(branches, windows, seconds)
                if combined:
                    return combined
            return result("unknown", "Нельзя однозначно разделить приросты на нескольких входах цели.")
        if first_hop is not None and len(candidates) > 1:
            return result("unknown", "На промежуточном узле ветви смешиваются.")
        if received is not None and ports:
            if all(peer == external for peer, _, _ in candidates):
                kind, reason, estimates = _estimate_on_path(ports, windows, received, node, peers, seconds)
                return {**result(kind, reason), **estimates}
            if any(peer == external for peer, _, _ in candidates):
                return result("unknown", "Одновременно выросли внешний вход к цели и внутренний вход маршрутизатора.")
        if anchor is None and candidates:
            _, changes, noise = max(candidates, key=lambda row: min(row[1]))
            anchor = changes, noise
        matching = []
        for peer, changes, noise in candidates:
            # Малые колебания фоновых потоков не принадлежат прослеживаемому всплеску.
            comparable = [abs(delta - expected) <= max(noise + anchor[1], 0.25 * expected)
                          for delta, expected in zip(changes, anchor[0])]
            if min(changes) > noise and all(comparable):
                matching.append(peer)
            elif peer == external or any(delta > max(noise, 0.5 * expected) for delta, expected in zip(changes, anchor[0])):
                return result("unknown", "В соседних окнах или на соседних портах прирост не согласуется.")
        external_matches = bool(external and matching == [external])
        if (not matching or external_matches) and (ports or external_matches) and attrs.get("is_operator_border"):
            if received is not None and ports:
                return result("unknown", "На внутренних входах есть прирост, происхождение остатка неоднозначно.")
            for counts, expected in zip((alarm, issue), anchor[0]):
                total_rise = sum(max(0, counts[p, node] - baseline[p, node]) for p in peers)
                if total_rise >= 0.5 * expected:
                    return result("unknown", "Совокупный прирост на внутренних входах может объяснять всплеск.")
            if external:
                if matching:
                    return result("external", "В обоих окнах датчик внешнего стыка видит входящий всплеск, "
                                  "который прослеживается до цели.")
                if _noise(baseline[external, node]) >= 0.5 * min(anchor[0]):
                    return result("unknown", "Фон внешнего стыка не позволяет различить прирост такого размера.")
                return result("router_local", f"Прирост начинается на выходе {node}. На измеренных внешнем "
                              "и внутренних входах сопоставимого прироста нет.")
            return {**result("external", "Прирост впервые виден на пограничном маршрутизаторе. "
                             "На его внутренних входах сопоставимого прироста нет."),
                    "border_inputs": [reading(p, node) for p in peers]}
        if not matching:
            return result("unknown", "Устойчивая цепочка до абонента или внешнего стыка не прослеживается.")
        if len(matching) != 1 or matching[0] in path:
            return result("unknown", "Несколько входов или замкнутая цепочка дают неоднозначные показания.")
        peer, = matching
        ports.append(reading(peer, node))
        path.append(peer)


def format_origin(row):
    hypothesis = row["origin_hypothesis"]
    label = {"subscriber": "от абонента", "external": "извне", "router_local": "от самого маршрутизатора",
             "mixed": "извне и от самого маршрутизатора",
             "unknown": "не определено"}[hypothesis["origin"]]
    paths = hypothesis.get("observed_paths", [hypothesis["observed_path"]])
    if len(paths) > 1:
        label = "от абонента и через пограничный маршрутизатор"
    path = ", ".join(" → ".join(branch) for branch in paths)
    text = (f"Предполагаемое происхождение нагрузки для {row['target_id']} — {label}. "
            + (f"Наблюдаемые пути {path}. " if len(paths) > 1 else f"Наблюдаемый путь {path}. " if path else "")
            + hypothesis["reason_ru"])
    port = hypothesis.get("external_ingress")
    if port:
        text += (f" Вход {port['from']} → {port['to']} в пак/с — эталон {port['t0_pps']:g}, "
                 f"сигнал {port['alarm_pps']:g}, выпуск {port['issue_pps']:g}.")
    if hypothesis.get("contributions"):
        estimate = hypothesis["contributions"]["issue"]
        if "subscriber_pps" in estimate:
            text += (f" От абонента при выпуске — {estimate['subscriber_pps']:g} пак/с "
                     f"({estimate['subscriber_percent']:g}%).")
        text += (f" Прирост к цели при выпуске — извне {estimate['external_pps']:g} пак/с "
                 f"({estimate['external_percent']:g}%), от {port['to']} {estimate['router_local_pps']:g} пак/с "
                 f"({estimate['router_local_percent']:g}%).")
    return text
