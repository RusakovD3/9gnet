"""Проверить выданные прогнозы последствий по будущим измерениям одного прогона."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

def varying_demand(expected_count, *, node_id, step, seed=391):
    """Отложенный профиль обычного спроса, независимый от расписания воздействий."""
    from src.gnet9.normal_traffic import poisson_arrivals

    factor = 1 + .12 * np.sin(2 * np.pi * step / 32)
    return poisson_arrivals(factor * expected_count, node_id=node_id, step=step, seed=seed)


def compare_at_alarm_budget(views, calibration, *, horizon_seconds=20):
    """Задержать выдачу до N последовательных прогнозов того же нарушения."""
    from src.gnet9.service_forecast import METHODS, _score_window

    if calibration is None:
        # Число подтверждений подбирается только в выделенном полном прогоне.
        candidates = {method: [1, 2, 3, 5, 10, None] for method in METHODS}
    else:
        candidates = {m: [n] for m, n in calibration["confirmation_samples"].items()}
    selected, scores = {}, {}
    for method, options in candidates.items():
        best = None
        for required in options:
            filtered, previous = [], {}
            for view in views:
                warnings, current = [], {}
                for w in view["warnings"]:
                    if w["method"] != method or w["horizon_seconds"] > horizon_seconds:
                        continue
                    key = w["service"], w["flow_id"], w["criterion"]
                    current[key] = previous.get(key, 0) + 1
                    if required is not None and current[key] >= required:
                        warnings.append(w)
                filtered.append({**view, "warnings": warnings})
                previous = current
            row, _ = _score_window(filtered, method, horizon_seconds)
            if calibration is None and (row["false_alarms"] or row["censored"]):
                continue
            quality = (row["hits"], sum(row["lead_seconds"]))
            if best is None or quality > best:
                best = quality
                selected[method] = required
                scores[method] = {k: v for k, v in row.items() if k != "by_service"}
    return {"validation_budget_false_alarms_per_hour": 0, "confirmation_samples": selected,
            "matching_horizon_seconds": horizon_seconds,
            "selection_run": "predictive-demo/11", "methods": scores}


def main():
    from src.gnet9.dynamics import DynamicsConfig, simulate_stationary_dynamics
    from src.gnet9.run_report import evaluate_consequences
    from src.gnet9.topology_builder import GNetBaselineBuilder

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", choices=["none", "mitre-demo", "predictive-demo"], default="predictive-demo")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--step-seconds", type=int, default=2)
    parser.add_argument("--steps", type=int, default=60)
    parser.add_argument("--start-step", type=int)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    config = DynamicsConfig(step_seconds=args.step_seconds, step_count=args.steps,
                            attack_start_step=args.start_step, attack_seed=args.seed,
                            attack_scenario=args.scenario, snapshot_detail="summary", packet_detail="summary")
    run = simulate_stationary_dynamics(GNetBaselineBuilder().build(), config, compact_traffic_history=True)
    result = {"config": config.to_dict(), "consequence_forecast": evaluate_consequences(run["snapshots"])}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2), encoding="utf-8")
    print(f"Выдано прогнозов: {result['consequence_forecast']['issued_count']}. Отчёт: {args.output}")


if __name__ == "__main__":
    main()
