"""Разреженный S[вершина, уровень, инцидентность, показатель, время]."""

import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from .runtime_metrics import compact_runtime_state


def _rows(state, runtime, levels):
    for level, items in state["by_level"].items():
        for item in items:
            entity = item["node_id"] if item["scope"] == "node" else (item["source"], item["target"])
            yield level, entity, item["tensor_name"], item["metrics"], item["units"], ()
    if not runtime:
        return
    data = compact_runtime_state(runtime)
    units = dict(zip(data["vertex_metric_names"], data["vertex_units"]))
    extra_units = {"attack_arrival_rate_pps": "packets/s", "jitter_ms": "ms",
                   "destroyed_fraction": "ratio", "utilization_rho": "ratio"}
    for i, node in enumerate(data["node_ids"]):
        yield levels[node], node, "vertex", dict(zip(units, data["vertex_vectors"][i])), units, ()
        extra = (data["node_attack_arrival_rates_pps"][i], data["node_jitter_ms"][i],
                 data["node_destroyed_fractions"][i], data["node_offered_loads"][i])
        yield levels[node], node, "queue", dict(zip(extra_units, extra)), extra_units, ()
    units = dict(zip(data["edge_metric_names"], data["edge_units"]))
    for i, edge in enumerate(data["edge_ids"]):
        missing = () if data["edge_jitter_available"][i] else ("jitter_ms",)
        yield "L3", tuple(edge), "link", dict(zip(units, data["edge_vectors"][i])), units, missing
        extra = {"syn_to_ack_ratio": data["edge_syn_to_ack_ratios"][i],
                 "drop_fraction": data["edge_drop_fractions"][i],
                 "propagation_configured": data["edge_propagation_configured"][i],
                 "reliability_configured": data["edge_reliability_configured"][i]}
        yield "L3", tuple(edge), "counters", extra, {
            "syn_to_ack_ratio": "ratio", "drop_fraction": "ratio",
            "propagation_configured": "boolean", "reliability_configured": "boolean"}, ()


class TensorSeries:
    """Постоянные координаты записываются один раз. Нулевая связь означает вершину."""

    def __init__(self, model):
        self.levels = dict(model.graph.nodes(data="level"))
        self.nodes = sorted(self.levels)
        self.neighbours = [sorted(model.graph[node]) for node in self.nodes]
        self.times = []
        self.frames = []
        self.available = []
        self.schema = []

    def observe(self, seconds, state, runtime):
        if self.times and seconds <= self.times[-1]:
            raise ValueError("Время кадра должно расти")
        values, mask = [], []
        schema = []
        for level, entity, group, metrics, units, missing in _rows(state, runtime, self.levels):
            schema.append((level, entity, group, tuple(metrics), tuple(units.get(k) for k in metrics)))
            for key, value in metrics.items():
                values.append(0. if value is None else value)
                mask.append(value is not None and key not in missing)
        if self.times and schema != self.schema:
            raise ValueError("Изменились оси тензора")
        frame = np.array(values, dtype=float)
        if not np.all(np.isfinite(frame)):
            raise ValueError("Тензор содержит нечисловое значение")
        self.schema = schema
        self.times.append(seconds)
        self.frames.append(frame)
        self.available.append(np.array(mask, dtype=bool))

    def _index(self):
        node_index = {node: i for i, node in enumerate(self.nodes)}
        attributes, coordinates = {}, []
        for level, entity, group, names, units in self.schema:
            edge = isinstance(entity, tuple)
            i = node_index[entity[0] if edge else entity]
            j = 1 + self.neighbours[i].index(entity[1]) if edge else 0
            # EDGE остаётся самостоятельным набором показателей линии на L3.
            layer = 3 if level == "EDGE" else int(level[1:])
            for name, unit in zip(names, units):
                attr = (level, group, name, unit)
                k = attributes.setdefault(attr, len(attributes))
                coordinates.append((i, layer, j, k))
        if len(set(coordinates)) != len(coordinates):
            raise ValueError("Повтор координаты тензора")
        return {"nodes": self.nodes, "neighbours": self.neighbours, "attributes": list(attributes),
                "shape": [len(self.nodes), 9, 1 + max(map(len, self.neighbours)), len(attributes), len(self.times)]}, np.array(coordinates, dtype=np.int32)

    def save(self, path):
        """Сверить координаты, маску и все float64 после чтения, затем заменить файл."""
        if not self.times:
            raise ValueError("Нет снимков для записи")
        index, coordinates = self._index()
        path = Path(path)
        with NamedTemporaryFile(dir=path.parent, suffix=".npz", delete=False) as handle:
            staged = Path(handle.name)
        try:
            np.savez_compressed(staged, index=json.dumps(index), coordinates=coordinates, seconds=self.times,
                                values=self.frames, available=self.available)
            with np.load(staged, allow_pickle=False) as archive:
                rows = _decode_index(archive)
                expected = [(level, entity, group, key, unit)
                            for level, entity, group, names, units in self.schema
                            for key, unit in zip(names, units)]
                if (rows != expected or not np.array_equal(archive["seconds"], self.times)
                        or not np.array_equal(archive["values"], self.frames)
                        or not np.array_equal(archive["available"], self.available)):
                    raise ValueError("Нарушена обратимость записи тензора")
            staged.replace(path)
        finally:
            staged.unlink(missing_ok=True)
        return {"shape": index["shape"], "stored_per_step": len(coordinates),
                "reconstructed_fraction": 1., "available_count": int(np.count_nonzero(self.available))}


def _decode_index(archive):
    index = json.loads(archive["index"].item())
    result = []
    for i, layer, slot, k in archive["coordinates"]:
        node = index["nodes"][i]
        entity = (node, index["neighbours"][i][slot - 1]) if slot else node
        level, group, name, unit = index["attributes"][k]
        if level != f"L{layer}" and not (level == "EDGE" and layer == 3):
            raise ValueError("Неверная ось уровня")
        result.append((level, entity, group, name, unit))
    return result


def read_tensor_frame(path, seconds, *, available_only=False):
    """Вернуть показатели по ключу (уровень, вершина или пара концов, группа)."""
    with np.load(path, allow_pickle=False) as archive:
        matches = np.flatnonzero(archive["seconds"] == seconds)
        if len(matches) != 1:
            raise KeyError(seconds)
        t = matches[0]
        result = {}
        for (level, entity, group, name, _), value, present in zip(
                _decode_index(archive), archive["values"][t], archive["available"][t]):
            if present or not available_only:
                result.setdefault((level, entity, group), {})[name] = float(value)
        return result
