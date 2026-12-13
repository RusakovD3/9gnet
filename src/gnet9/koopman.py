"""Наблюдение исправной сети и условный прогноз последствий зарегистрированного инцидента."""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
from math import ceil
from typing import Any

import numpy as np

from .kalman import DiagonalKalmanFilter, DEFAULT_PROCESS_VARIANCE, DEFAULT_MEASUREMENT_VARIANCE
from .local_observation import LocalObservationFilter, is_smoothable_metric
from .incident_analysis import observed_node_metrics, observed_target_load_ranges, interpret_incident
from .forecast_window import ForecastWindow
from .incident_forecast import IncidentMonitor, ServerPeakHistory, geometric_alarm, issue_consequences, measured_signatures
from .arbitrator import build_trigger_card, evaluate_defense_game
from .l1_d0sl import measured_tier_compliance, sla_flow_count
from .constants import SLA_PRIORITY_ORDER
from .metrics import gold_threat_proximity_view
from .routing import FixedTopologyRoutes
from .source_origin import classify_origin, read_destination_counts, read_port_counts
from .tensor_matrix import TensorKroneckerKoopman, TensorMatrixView, TensorLevelMatrix


THREAT_METRICS = {
    "OBS.dns_query_pressure_ratio",
    "OBS.application_work_pressure_ratio",
    "OBS.legitimate_loss_ratio",
    "OBS.legitimate_delivery_ratio",
    "OBS.gold_sla_compliance_ratio",
    "OBS.maximum_target_utilization_percent",
    "OBS.suspicious_source_count",
    "OBS.source_entropy_ratio",
    "OBS.scan_rate_pps",
    "OBS.traffic_acceleration_ratio",
    "OBS.syn_backlog_growth_ratio",
    "OBS.power_control_anomaly_ratio",
    "OBS.power_voltage_sag_ratio",
    "OBS.battery_discharge_rate_ratio",
    "OBS.authentication_failure_rate_per_second",
    "OBS.authentication_failure_ratio",
    "OBS.account_lockout_pressure",
    "OBS.state_hausdorff_distance",
    "OBS.state_hausdorff_normalized",
    "OBS.coordinate_hausdorff_distance",
    "OBS.target_concentration_ratio",
    "OBS.rerouted_gold_flow_count",
    "OBS.rerouted_silver_flow_count",
    "OBS.rerouted_bronze_flow_count",
    "OBS.isolated_flow_count",
    "OBS.service_failover_count",
    "OBS.route_change_ratio",
    "OBS.maximum_post_remap_utilization_percent",
    "OBS.gold_delivery_ratio",
    "OBS.silver_delivery_ratio",
    "OBS.bronze_delivery_ratio",
}

# Нормированная скорость роста V(t), при которой обратная связь Ляпунова
# считается полностью активной. Это явный инженерный масштаб контроллера,
# а не универсальная граница устойчивости для реального оператора связи.
LYAPUNOV_REMAP_RESPONSE_SCALE_PER_SECOND = 0.025

# При такте 2 с один прогноз последствий содержит десять следующих отсчётов.
KOOPMAN_MINIMUM_FORECAST_SECONDS = 20
# Доля отклонения, остающаяся за две секунды свободного восстановления.
THREAT_RETENTION_AT_TWO_SECONDS = 0.85
INPUT_SINGULAR_VALUE_TOLERANCE = 1e-7
DIAGONAL_RIDGE = 1e-4
MAXIMUM_NOMINAL_COEFFICIENT = 0.995


def _physical_domains(names: list[str]) -> dict[str, dict[str, float | None]]:
    """Пределы компактного вектора в исходных единицах симулятора."""
    fractions = {
        "L1.sla_margin.min", "L2.stability_margin.min", "EDGE.stability_margin.min",
        "EDGE.loss_probability.max", "L8.terrain_risk.max", "L7.remap_pressure.mean",
        "OBS.state_hausdorff_normalized", "OBS.account_lockout_pressure",
    }
    nonnegative = {
        "L1.traffic_intensity_rho.mean", "EDGE.utilization.mean",
        "L7.gold_threat_minimum_distance_ms.mean", "L7.koopman_residual.mean",
        "OBS.normal_arrival_rate_pps",
    }
    percentages = {"L2.cpu_load_percent.max", "L2.ram_load_percent.max",
                   "OBS.maximum_target_utilization_percent"}
    reserved = {"OBS.rerouted_gold_flow_count", "OBS.rerouted_silver_flow_count",
                "OBS.rerouted_bronze_flow_count", "OBS.isolated_flow_count",
                "OBS.service_failover_count", "OBS.route_change_ratio",
                "OBS.maximum_post_remap_utilization_percent"}
    domains = {}
    for name in names:
        lower = 0.0 if name in THREAT_METRICS | nonnegative | percentages | fractions else None
        upper = None
        if name in reserved:
            upper = 0.0
        elif name in percentages:
            upper = 100.0
        elif name in fractions or (name in THREAT_METRICS and name.endswith("_ratio")):
            upper = 1.0
        domains[name] = {"lower": lower, "upper": upper}
    return domains


def _input_spectrum(inputs: np.ndarray) -> dict[str, Any]:
    """SVD входов до регуляризации, в единицах нормированного состояния."""
    singular = np.linalg.svd(inputs, compute_uv=False)
    retained = singular[singular > INPUT_SINGULAR_VALUE_TOLERANCE]
    return {"singular_values": singular.tolist(), "rank": int(retained.size),
            "feature_count": inputs.shape[1], "absolute_tolerance": INPUT_SINGULAR_VALUE_TOLERANCE,
            "condition_number_on_retained_subspace": (
                float(retained[0] / retained[-1]) if retained.size else None)}


def _healthy_quality_observation(metric_names, vector, attack_state) -> bool:
    """Даже слабое нарушение SLA/потери исключают наблюдение из нормы.

    Проверяются исходные значения, до фильтра и прогноза. Отсутствующий
    показатель не заменяется выдуманным измерением. Допуск 1e-9 относится
    только к погрешности представления долей, а не к допустимому ущербу.
    """
    full_ratios = {"OBS.gold_sla_compliance_ratio", "OBS.legitimate_delivery_ratio",
                   "OBS.gold_delivery_ratio", "OBS.silver_delivery_ratio", "OBS.bronze_delivery_ratio"}
    zero_counts = {"OBS.legitimate_loss_ratio",
                   "OBS.isolated_flow_count", "OBS.rerouted_gold_flow_count",
                   "OBS.rerouted_silver_flow_count", "OBS.rerouted_bronze_flow_count",
                   "OBS.service_failover_count", "OBS.route_change_ratio"}
    for name, value in zip(metric_names, vector):
        if name == "EDGE.utilization.mean" and value > 1.0:
            return False
        if name in full_ratios and value < 1.0 - 1e-9:
            return False
        if name in zero_counts and abs(value) > 1e-9:
            return False
    for tier in attack_state.get("sla_restoration", {}).get("tiers", []):
        observed = measured_tier_compliance(tier)
        if observed is not None and observed < 1.0:
            return False
    return True


def forecast_horizon_steps_for_sample_period(step_seconds: int) -> int:
    """Первый полный отсчёт на горизонте не менее 20 с: при шаге 7 с это 3 шага."""
    if step_seconds <= 0:
        raise ValueError("Период наблюдений должен быть положительным")
    return ceil(KOOPMAN_MINIMUM_FORECAST_SECONDS / step_seconds)


@dataclass
class KoopmanOnlineAnalyzer:
    """Online Koopman/DMD state trained around ideal t0."""

    metric_names: list[str]
    reference_vector: np.ndarray
    scale_vector: np.ndarray
    ideal_operator: np.ndarray
    observed_operator: np.ndarray
    training_residual: float
    step_seconds: int
    reference_context: dict[str, Any]
    input_sum_squares: np.ndarray
    transition_sum_products: np.ndarray
    observed_input_qr: np.ndarray
    observed_input_low: np.ndarray
    observed_input_high: np.ndarray
    lyapunov_matrix: np.ndarray
    lyapunov_solver_iterations: int
    lyapunov_solver_residual: float
    maximum_forecast_horizon_steps: int = 5
    previous_vector: np.ndarray | None = None
    previous_unavailable_metrics: frozenset = frozenset()
    previous_time_seconds: int | None = None
    previous_target_ranges: dict[str, tuple[float, float]] | None = None
    reference_port_counts: dict = field(default_factory=dict)
    previous_port_counts: dict = field(default_factory=dict)
    reference_destinations: dict = field(default_factory=dict)
    previous_destinations: dict = field(default_factory=dict)
    server_reference_cpu: dict[str, float] = field(default_factory=dict)
    server_peak_histories: dict[str, ServerPeakHistory] = field(default_factory=dict)
    previous_analysis_operator_revision: int | None = None
    analysis_revision: int = 0
    operator_revision: int = 0
    nominal_observation_count: int = 0
    previous_transition_was_nominal: bool = True
    tensor_koopman: TensorKroneckerKoopman | None = None
    kalman_filter: DiagonalKalmanFilter | None = None
    local_filter: LocalObservationFilter | None = None
    tensor_filters: dict[str, DiagonalKalmanFilter] = field(default_factory=dict)
    incident_monitor: IncidentMonitor = field(default_factory=IncidentMonitor)
    window: ForecastWindow = field(default_factory=ForecastWindow)

    @classmethod
    def from_t0(
        cls,
        model,
        state_vector: dict[str, Any],
        *,
        tensor_matrices: TensorMatrixView | None = None,
        step_seconds: int,
        runtime_state: dict[str, Any] | None = None,
        kalman_process_variance: float = DEFAULT_PROCESS_VARIANCE,
        kalman_measurement_variance: float = DEFAULT_MEASUREMENT_VARIANCE,
    ) -> "KoopmanOnlineAnalyzer":
        metric_names = list(state_vector["metric_names"])
        if not isinstance(step_seconds, (int, np.integer)) or isinstance(step_seconds, bool) or step_seconds <= 0:
            raise ValueError("Период наблюдений должен быть положительным целым числом секунд")
        reference = np.array(state_vector["vector"], dtype=float, copy=True)
        if (not metric_names or len(set(metric_names)) != len(metric_names)
                or reference.shape != (len(metric_names),) or not np.isfinite(reference).all()):
            raise ValueError("Эталону нужны уникальные имена и конечное значение каждой координаты")
        scale = _scale_vector(metric_names, reference)
        training = _ideal_training_vectors(metric_names, reference, scale)
        normalized_training = (training - reference) / scale
        x = normalized_training[:-1].T
        y = normalized_training[1:].T
        diagonal = np.sum(x * y, axis=1) / (np.sum(x * x, axis=1) + DIAGONAL_RIDGE)
        operator = np.diag(np.clip(diagonal, 0.0, MAXIMUM_NOMINAL_COEFFICIENT))
        operator = _stabilize_threat_dimensions(operator, metric_names, step_seconds)
        residual = _training_residual(operator, normalized_training)
        lyapunov_matrix, lyapunov_iterations, lyapunov_residual = _discrete_lyapunov_matrix(operator)
        servers = {node for node, attrs in model.graph.nodes(data=True) if attrs.get("role") == "service-server"}
        server_reference_cpu = {}
        for node, metrics in observed_node_metrics(runtime_state, servers).items():
            cpu = metrics.get("cpu_load_percent")
            if isinstance(cpu, (int, float)) and not isinstance(cpu, bool) and 0 <= cpu <= 100:
                server_reference_cpu[node] = float(cpu)
        return cls(
            metric_names=metric_names,
            server_reference_cpu=server_reference_cpu,
            reference_port_counts=read_port_counts(runtime_state),
            reference_destinations=read_destination_counts(runtime_state),
            server_peak_histories={node: ServerPeakHistory() for node in server_reference_cpu},
            kalman_filter=DiagonalKalmanFilter(len(metric_names),
                process_variance=kalman_process_variance,
                measurement_variance=kalman_measurement_variance),
            local_filter=(LocalObservationFilter(runtime_state, model=model, step_seconds=step_seconds,
                process_variance=kalman_process_variance,
                measurement_variance=kalman_measurement_variance)
                if runtime_state is not None else None),
            reference_vector=reference,
            scale_vector=scale,
            ideal_operator=operator,
            observed_operator=operator.copy(),
            training_residual=residual,
            step_seconds=step_seconds,
            reference_context=_reference_context(
                model,
                metric_names=metric_names,
                reference=reference,
                operator=operator,
                training_sample_count=int(training.shape[0]),
                training_rank=int(np.linalg.matrix_rank(normalized_training)),
                input_spectrum=_input_spectrum(x.T),
            ),
            input_sum_squares=np.zeros_like(reference),
            transition_sum_products=np.zeros_like(reference),
            observed_input_qr=np.empty((0, len(reference))),
            observed_input_low=np.full_like(reference, np.inf),
            observed_input_high=np.full_like(reference, -np.inf),
            lyapunov_matrix=lyapunov_matrix,
            lyapunov_solver_iterations=lyapunov_iterations,
            lyapunov_solver_residual=lyapunov_residual,
            maximum_forecast_horizon_steps=forecast_horizon_steps_for_sample_period(step_seconds),
            tensor_koopman=(
                TensorKroneckerKoopman.from_reference(tensor_matrices, model=model)
                if tensor_matrices is not None
                else None
            ),
        )

    def analyze_step(
        self,
        model,
        state_vector: dict[str, Any],
        *,
        tensor_matrices: TensorMatrixView | None = None,
        attack_state: dict[str, Any],
        step_index: int,
        time_seconds: int,
        runtime_state: dict[str, Any] | None = None,
        routing: FixedTopologyRoutes | None = None,
        flows=None,
    ) -> dict[str, Any]:
        raw_current = np.asarray(state_vector["vector"], dtype=float)
        if (list(state_vector.get("metric_names", self.metric_names)) != self.metric_names
                or raw_current.shape != self.reference_vector.shape or not np.isfinite(raw_current).all()):
            raise ValueError("Ожидается конечный вектор в порядке координат эталона")
        last_step = self.incident_monitor.last_step
        if last_step is not None and step_index <= last_step:
            raise ValueError("Шаг наблюдения должен расти")
        if not np.isfinite(time_seconds) or (last_step is not None and
                time_seconds - self.previous_time_seconds != (step_index - last_step) * self.step_seconds):
            raise ValueError("Время наблюдения не соответствует шагу и периоду дискретизации")
        adjacent = last_step == step_index - 1
        self.analysis_revision += 1
        # Текущий снимок является атомарным: residual, rollout, спектр и
        # Ляпунов используют одну и ту же пару K/P. Возможное online-обновление
        # выполняется лишь после анализа и становится рабочим со следующего шага.
        operator_revision_used = self.operator_revision
        operator_used = self.observed_operator.copy()
        lyapunov_matrix_used = self.lyapunov_matrix.copy()
        lyapunov_solver_iterations_used = self.lyapunov_solver_iterations
        lyapunov_solver_residual_used = self.lyapunov_solver_residual
        nominal_observation_count_used = self.nominal_observation_count
        observed_spectrum = _input_spectrum(self.observed_input_qr)
        observed_spectrum["sample_count"] = nominal_observation_count_used
        operator_fingerprint_used = _matrix_fingerprint(operator_used)
        lyapunov_fingerprint_used = _matrix_fingerprint(lyapunov_matrix_used)
        unavailable = frozenset(state_vector.get("unavailable_metric_names", ()))
        current = (np.where(np.isin(self.metric_names, list(unavailable)), self.reference_vector, raw_current)
                   if unavailable else raw_current)
        raw_normalized = self._normalize(current)
        signatures = measured_signatures(attack_state)
        target_ranges = observed_target_load_ranges(attack_state)
        sensor_targets = sorted({row["sensor_node_id"] for row in signatures})
        target_rows = attack_state.get("target_observations")
        recovery_observed = isinstance(target_rows, (list, tuple)) and any(
            isinstance(row, dict) and row.get("power_runtime_phase") in ("rebooting", "health_check", "battery_recharge")
            for row in target_rows
        )
        route_hausdorff = attack_state.get("route_observation", {
            "metric": "maximum_per_flow_gold_route_hausdorff_latency",
            "distance_ms": 0.0,
            "normalized_distance": 0.0,
            "changed_gold_flow_count": 0,
            "gold_flow_count": 0,
        })
        healthy_quality = _healthy_quality_observation(self.metric_names, current, attack_state)
        if self.kalman_filter is None:
            self.kalman_filter = DiagonalKalmanFilter(len(self.metric_names))
        filter_mask = np.asarray([name not in THREAT_METRICS and is_smoothable_metric(name)
                                  for name in self.metric_names])
        # Наблюдаемая угроза не меняет сохранённую оценку исправной сети.
        # Её текущий ущерб проходит в прогноз без задержки от сглаживания.
        filter_applied = healthy_quality and not sensor_targets and not recovery_observed and not unavailable
        local_observation = (
            self.local_filter.analyze(
                runtime_state, nominal=filter_applied, step_index=step_index,
                event_active=bool(sensor_targets), diagnostic_masks=False,
            )
            if self.local_filter is not None and runtime_state is not None else None
        )
        tensor_input = self._filter_tensor_observation(tensor_matrices) if filter_applied else tensor_matrices
        tensor_matrix_koopman = (
            self.tensor_koopman.analyze(tensor_input)
            if self.tensor_koopman is not None and tensor_input is not None
            else {
                "model": "factorised_kronecker_tensor_koopman", "available": False,
                "semantics_ru": "Матрицы тензоров не переданы в этот вызов анализатора.",
            }
        )
        tensor_matrix_koopman["input_kalman_filtered"] = (
            filter_applied and self.tensor_koopman is not None and tensor_input is not None
        )
        z_current = (self.kalman_filter.update(raw_normalized, filter_mask)
                     if filter_applied else raw_normalized.copy())
        current = np.where(filter_mask & filter_applied, self._denormalize(z_current), current)
        residual = 0.0
        transition_residual_vector = np.zeros_like(z_current)
        paired_current = z_current
        if adjacent:
            z_previous = self._normalize(self.previous_vector)
            # Новое или исчезнувшее измерение не задаёт разность между отсчётами.
            missing_pair = unavailable | self.previous_unavailable_metrics
            if missing_pair:
                common = ~np.isin(self.metric_names, list(missing_pair))
                z_previous = np.where(common, z_previous, 0.)
                paired_current = np.where(common, z_current, 0.)
            predicted_current = operator_used @ z_previous
            transition_residual_vector = paired_current - predicted_current
            residual = _rms(transition_residual_vector)

        deviation = _rms(z_current)
        operator_drift = _operator_drift(operator_used, self.ideal_operator)
        anonymous_targets = geometric_alarm(
            local_observation, flows=flows, degraded=not healthy_quality and not sensor_targets and not recovery_observed,
        )
        incident, due = self.incident_monitor.observe(
            step=step_index, time=time_seconds, signatures=signatures, geometric_targets=anonymous_targets,
            local=local_observation, runtime_state=runtime_state, model=model,
        )
        load_metric = "OBS.maximum_target_utilization_percent"
        current_loads = {} if load_metric in unavailable else (target_ranges or {})
        previous_loads = self.previous_target_ranges or {}
        if not adjacent or load_metric in self.previous_unavailable_metrics:
            previous_loads = {}
        for node, history in self.server_peak_histories.items():
            history.observe(current_loads.get(node), previous_loads.get(node))
        current_ports = read_port_counts(runtime_state)
        current_destinations = read_destination_counts(runtime_state)
        self.window.observe(self.metric_names, z_current, unavailable, adjacent)
        if due:
            # Все одновременные эпизоды используют один сетевой прогноз.
            rows = interpret_incident(due["evidence"], step_seconds=self.step_seconds,
                                      spectral_radius=float(max(abs(np.linalg.eigvals(operator_used)), default=0.)))
            window = self.window.project(rows["classifications"], self.maximum_forecast_horizon_steps,
                                         due["continued"])
            window[0]["service_count"] = len(model.services)
            rollout = dict(window=window,
                names=self.metric_names, reference=self.reference_vector, scales=self.scale_vector,
                current=z_current, previous=z_previous, operator=operator_used,
                energy_matrix=lyapunov_matrix_used, revision=operator_revision_used,
                step_seconds=self.step_seconds, horizon_steps=self.maximum_forecast_horizon_steps,
                target_ranges=target_ranges, previous_target_ranges=self.previous_target_ranges,
                server_reference_cpu=self.server_reference_cpu,
                server_peak_histories=self.server_peak_histories,
                unavailable_metrics=unavailable, previously_unavailable_metrics=self.previous_unavailable_metrics,
            )
            for case, observations in zip(incident["cases"], due["cases"]):
                issue_consequences(case, observations, network_continued=due["continued"], **rollout)
            if len(incident["cases"]) == 1:
                # Один эпизод задаёт также общий прогноз сети на этом шаге.
                case = incident["cases"][0]
                incident.update({key: value for key, value in case.items() if key not in
                                 {"incident_id", "ambiguous_observation", "detection"}})
            else:
                issue_consequences(incident, due, **rollout)
            targets = [t for case in incident["cases"] for t in case["target_ids"]]
            ambiguous_targets = {t for case in incident["cases"] for t in case["target_ids"]
                                 if case["ambiguous_observation"] or targets.count(t) > 1}
            origins = {}
            for view in [*incident["cases"], incident]:
                for row in view["interpretation"]["classifications"]:
                    target = row["target_id"]
                    if target not in origins:
                        origins[target] = classify_origin(model.graph, target, self.reference_port_counts,
                                                          self.previous_port_counts if adjacent else {},
                                                          current_ports, self.step_seconds,
                                                          ambiguous=target in ambiguous_targets,
                                                          destination_frames=(self.reference_destinations,
                                                                              self.previous_destinations,
                                                                              current_destinations))
                    row["origin_hypothesis"] = origins[target]
            if local_observation is not None:
                self.local_filter.reset_after_forecast(local_observation)
        self.incident_monitor.reassess(incident, step_seconds=self.step_seconds)
        horizon_forecasts = incident["horizons"]
        forecast_risk = incident.get("consequence_pressure", 0.)
        classifications = incident.get("interpretation", {}).get("classifications", [])
        observed_kind = "+".join(sorted({row["kind"] for row in classifications})) or "none"
        threat_proximity = gold_threat_proximity_view(
            model, {"events": [{"target_id": target, "routes": []} for target in incident["target_ids"]]},
            routing=routing,
        )
        support_ranges = [[float(lo), float(hi)] if lo <= hi else None
                          for lo, hi in zip(self.observed_input_low, self.observed_input_high)]

        # Для dV/dt оба соседних состояния всегда оцениваются одной формой
        # P_used. Если предыдущий шаг использовал иную ревизию, энергия его
        # состояния пересчитывается сейчас, а не смешивается с прежним базисом.
        comparable_previous_lyapunov = 0.0
        lyapunov_transition = None
        lyapunov_basis_rebased = bool(
            adjacent
            and self.previous_analysis_operator_revision is not None
            and self.previous_analysis_operator_revision != operator_revision_used
        )
        if adjacent:
            previous_raw_energy, comparable_previous_lyapunov = _lyapunov_state_energy(
                z_previous,
                lyapunov_matrix_used,
            )
            error_energy = lyapunov_matrix_used @ transition_residual_vector
            lyapunov_transition = {
                "unforced_delta_raw": -float(z_previous @ z_previous),
                "cross_term_raw": 2.0 * float(predicted_current @ error_energy),
                "residual_energy_raw": float(transition_residual_vector @ error_energy),
                "observed_delta_raw": float(paired_current @ lyapunov_matrix_used @ paired_current) - previous_raw_energy,
            }
        lyapunov_raw, lyapunov_value = _lyapunov_state_energy(
            z_current,
            lyapunov_matrix_used,
        )
        paired_value = (lyapunov_value if paired_current is z_current else
                        _lyapunov_state_energy(paired_current, lyapunov_matrix_used)[1])
        lyapunov_delta = paired_value - comparable_previous_lyapunov if adjacent else 0.
        lyapunov_derivative = lyapunov_delta / max(float(self.step_seconds), 1e-9)
        lyapunov_remap_pressure = min(
            1.0,
            max(0.0, lyapunov_derivative) / LYAPUNOV_REMAP_RESPONSE_SCALE_PER_SECOND,
        )
        finite_time_energy_growth = _finite_time_energy_growth_rate(
            comparable_previous_lyapunov,
            paired_value,
            self.step_seconds,
        ) if adjacent else 0.
        spectral_radius = float(max(abs(np.linalg.eigvals(operator_used)))) if operator_used.size else 0.0
        recommendation = _recommendation(
            forecast_risk, observed_kind, attack_state=attack_state, incident_confirmed=bool(due),
            lyapunov_remap_pressure=lyapunov_remap_pressure,
        )

        # Обучение номинальной динамике коммитится после завершения всех
        # вычислений снимка. Новые K/P не меняют ни одно значение текущего шага.
        update_applied_for_next_step = False
        nominal_now = filter_applied and incident["status"] == "monitoring"
        transition_accepted = adjacent and self.previous_transition_was_nominal and nominal_now
        if transition_accepted:
            z_previous_for_update = self._normalize(self.previous_vector)
            self.window.commit(step_index, self.metric_names, z_previous_for_update, z_current)
            self.nominal_observation_count += 1
            update_applied_for_next_step = self._update_observed_operator(
                z_previous_for_update,
                z_current,
            )
        operator_revision_after_update = self.operator_revision
        operator_fingerprint_after_update = _matrix_fingerprint(self.observed_operator)
        lyapunov_fingerprint_after_update = _matrix_fingerprint(self.lyapunov_matrix)
        spectral_radius_after_update = (
            float(max(abs(np.linalg.eigvals(self.observed_operator))))
            if self.observed_operator.size
            else 0.0
        )

        # Состояние становится предыдущим только после завершения анализа и
        # потенциального коммита модели для следующего шага.
        self.previous_vector = current.copy()
        self.previous_unavailable_metrics = unavailable
        self.previous_time_seconds = time_seconds
        self.previous_target_ranges = target_ranges
        self.previous_port_counts = current_ports
        self.previous_destinations = current_destinations
        self.previous_transition_was_nominal = nominal_now
        self.previous_analysis_operator_revision = operator_revision_used
        return {
            "model": "post_incident_conditional_koopman",
            "incident_forecast": incident,
            "kalman_filter": {
                "model": "diagonal_random_walk_on_normalized_observations",
                "process_variance": self.kalman_filter.process_variance,
                "measurement_variance": self.kalman_filter.measurement_variance,
                "applied_to_nominal_observation": filter_applied,
                "healthy_quality_observation": healthy_quality,
                "filtered_metric_names": [name for name, enabled in zip(self.metric_names, filter_mask) if enabled and filter_applied],
                "raw_normalized_vector": raw_normalized.tolist(),
                "filtered_normalized_vector": z_current.tolist(),
                "gain_vector": (self.kalman_filter.gain if filter_applied else np.ones_like(raw_normalized)).tolist(),
                "posterior_variance_vector": self.kalman_filter.variance.tolist(),
                "covariance_factorization": "diagonal_cholesky",
                "local_observation": local_observation,
                "koopman_input_uncertainty": {
                    "semantics": "one_step_propagated_input_noise_not_total_forecast_error",
                    "operator_revision_used": operator_revision_used,
                    "normalized_std_vector": np.sqrt(
                        (operator_used ** 2) @ np.where(
                            filter_mask & filter_applied, self.kalman_filter.variance,
                            self.kalman_filter.measurement_variance)
                    ).tolist(),
                },
                "filtered_normal_arrival_rate_pps": float(current[self.metric_names.index("OBS.normal_arrival_rate_pps")]) if "OBS.normal_arrival_rate_pps" in self.metric_names else None,
            },
            "training_reference": self.reference_context,
            "training_residual": round(self.training_residual, 8),
            "numeric_forecast_origin": {name: "incident_conditioned_koopman"
                                        for name in incident.get("spectrum", {}).get("metric_names", ())},
            "nominal_training": {
                "observation_eligible": nominal_now,
                "transition_accepted": transition_accepted,
                "input": "filtered_normalized_observations",
                "requires_two_healthy_observations": True,
                "observed_input_spectrum": observed_spectrum,
                "diagonal_coefficients_used": np.diag(operator_used).tolist(),
                "observed_normalized_input_ranges_used": support_ranges,
                "ridge_penalty": DIAGONAL_RIDGE,
                "maximum_coefficient": MAXIMUM_NOMINAL_COEFFICIENT,
            },
            "t0_signature": self.reference_context["t0_signature"],
            "step_index": step_index,
            "analysis_revision": self.analysis_revision,
            "transition_count": max(0, self.analysis_revision - 1),
            "operator_revision_used": operator_revision_used,
            "operator_revision_after_update": operator_revision_after_update,
            "update_applied_for_next_step": update_applied_for_next_step,
            "operator_update_effective_from_step": (
                step_index + 1 if update_applied_for_next_step else None
            ),
            "operator_revision_semantics": (
                "all_current_snapshot_metrics_use_operator_revision_used;"
                "operator_revision_after_update_is_effective_from_next_step"
            ),
            "time_seconds": time_seconds,
            "forecast_horizon_semantics": "consequences_after_observed_incident",
            "maximum_forecast_horizon_steps": len(horizon_forecasts),
            "maximum_forecast_horizon_seconds": self.step_seconds * len(horizon_forecasts),
            "configured_forecast_horizon_seconds": KOOPMAN_MINIMUM_FORECAST_SECONDS,
            "observation_cutoff_seconds": time_seconds,
            "future_schedule_used_by_predictor": False,
            "horizon_forecasts": horizon_forecasts,
            "tensor_matrix_koopman": tensor_matrix_koopman,
            "reference_distance": round(deviation, 6),
            "one_step_residual": round(residual, 6),
            "operator_drift_norm": round(operator_drift, 6),
            "operator_spectral_radius": round(spectral_radius, 6),
            "operator_spectral_radius_after_update": round(
                spectral_radius_after_update,
                6,
            ),
            "ideal_operator_fingerprint": _matrix_fingerprint(self.ideal_operator),
            # Совместимое поле теперь однозначно относится к K_used.
            "observed_operator_fingerprint": operator_fingerprint_used,
            "operator_fingerprint_used": operator_fingerprint_used,
            "operator_fingerprint_after_update": operator_fingerprint_after_update,
            # Старый флаг сохранён, но его временная семантика теперь явная.
            "online_baseline_update_applied": update_applied_for_next_step,
            "online_baseline_update_semantics": "committed_for_next_step_only",
            "observed_nominal_transition_count": nominal_observation_count_used,
            "observed_nominal_transition_count_after_update": self.nominal_observation_count,
            "online_operator_update_count": operator_revision_used,
            "online_operator_update_count_after_update": operator_revision_after_update,
            "baseline_frozen_due_to_threat": not nominal_now,
            "forecast_risk_score": forecast_risk,
            "risk_score_semantics": "largest_conditional_consequence_in_physical_range",
            "probability_is_calibrated": False,
            "current_attack_kind": observed_kind,
            "signature_entity_records": classifications,
            "current_attack_entity_records": classifications,
            "current_attack_target_ids": incident["target_ids"],
            "protective_pressure": forecast_risk,
            "alert_level": _alert_level(forecast_risk),
            "risk_state": {"issued": "active_attack", "pending": "detected_pending_forecast",
                           "active": "observed_incident", "monitoring": "nominal"}[incident["status"]],
            "lyapunov_value": round(lyapunov_value, 6),
            "lyapunov_raw_value": round(lyapunov_raw, 6),
            "lyapunov_delta": round(lyapunov_delta, 6),
            "lyapunov_transition": lyapunov_transition,
            "lyapunov_derivative_per_second": round(lyapunov_derivative, 6),
            "lyapunov_basis_rebased_after_operator_update": lyapunov_basis_rebased,
            "lyapunov_previous_state_recomputed_on_matrix_used": bool(
                self.analysis_revision > 1
            ),
            "lyapunov_remap_pressure": round(lyapunov_remap_pressure, 6),
            "lyapunov_remap_response_scale_per_second": LYAPUNOV_REMAP_RESPONSE_SCALE_PER_SECOND,
            "finite_time_energy_growth_rate_per_second": round(finite_time_energy_growth, 6),
            # Совместимый alias для прежних JSON-потребителей. Это не оценка
            # наибольшего FTLE нелинейной сети; точная семантика дана выше.
            "finite_time_lyapunov_exponent": round(finite_time_energy_growth, 6),
            "finite_time_metric_semantics": (
                "logarithmic_growth_rate_of_quadratic_lyapunov_energy_not_maximal_nonlinear_ftle"
            ),
            # Несуффиксные поля P описывают ту же ревизию, что residual/forecast.
            "lyapunov_matrix_fingerprint": lyapunov_fingerprint_used,
            "lyapunov_matrix_fingerprint_used": lyapunov_fingerprint_used,
            "lyapunov_matrix_fingerprint_after_update": lyapunov_fingerprint_after_update,
            "lyapunov_solver": {
                "equation": "K.T @ P @ K - P = -I",
                "applies_to": "unforced_linear_map_with_fixed_operator_revision",
                "method": "diagonal_closed_form" if lyapunov_solver_iterations_used == 0 else "smith_doubling_iteration",
                "operator_revision": operator_revision_used,
                "iterations": lyapunov_solver_iterations_used,
                "residual_frobenius": round(lyapunov_solver_residual_used, 8),
                "normalization": "z.T @ P @ z / trace(P)",
            },
            "lyapunov_solver_after_update": {
                "operator_revision": operator_revision_after_update,
                "iterations": self.lyapunov_solver_iterations,
                "residual_frobenius": round(self.lyapunov_solver_residual, 8),
                "update_applied_for_next_step": update_applied_for_next_step,
                "effective_from_step": (
                    step_index + 1 if update_applied_for_next_step else None
                ),
            },
            "lyapunov_trend": (
                "growing"
                if lyapunov_delta > 0.01
                else "recovering"
                if lyapunov_delta < -0.01
                else "stable"
            ),
            "threat_proximity": threat_proximity,
            "route_hausdorff": route_hausdorff,
            "predicted_next_vector": {
                "metric_names": list(horizon_forecasts[0]["metrics"]) if horizon_forecasts else [],
                "vector": list(horizon_forecasts[0]["metrics"].values()) if horizon_forecasts else [],
            },
            "top_residual_metrics": _top_residuals(self.metric_names, transition_residual_vector),
            "arbitrator_recommendation": recommendation,
        }

    def _filter_tensor_observation(self, observation: TensorMatrixView | None) -> TensorMatrixView | None:
        """Очистить обычные показатели по локальным осям, сохранив исходный снимок."""
        if observation is None or self.tensor_koopman is None:
            return observation
        matrices = {}
        for level in observation.levels:
            observed = observation.matrices[level]
            reference = self.tensor_koopman.reference.matrices[level]
            if (observed.entity_ids != reference.entity_ids
                    or observed.metric_names != reference.metric_names):
                raise ValueError("Оси фильтра тензора должны совпадать с t0")
            if not observed.values.size:
                matrices[level] = observed
                continue
            scale = np.maximum(np.abs(reference.values), 1.0)
            normalized = (observed.values - reference.values) / scale
            mask = np.broadcast_to([is_smoothable_metric(name) for name in observed.metric_names],
                                   observed.values.shape)
            if level not in self.tensor_filters:
                self.tensor_filters[level] = DiagonalKalmanFilter(normalized.size,
                    process_variance=self.kalman_filter.process_variance,
                    measurement_variance=self.kalman_filter.measurement_variance)
            filtered = self.tensor_filters[level].update(normalized.ravel(), mask.ravel())
            values = np.where(mask, reference.values + filtered.reshape(normalized.shape) * scale,
                              observed.values)
            matrices[level] = TensorLevelMatrix(level, observed.entity_ids, observed.metric_names, values)
        return TensorMatrixView(observation.levels, matrices)

    def _normalize(self, vector: np.ndarray) -> np.ndarray:
        return (vector - self.reference_vector) / self.scale_vector

    def _denormalize(self, normalized: np.ndarray) -> np.ndarray:
        return self.reference_vector + normalized * self.scale_vector

    def _update_observed_operator(self, previous: np.ndarray, current: np.ndarray) -> bool:
        # Рабочий оператор учится и на небольших изменениях исправного трафика.
        # reference_vector и ideal_operator остаются неизменным эталоном t0.
        # Диагональная DMD использует только пары одной координаты.
        self.input_sum_squares += previous * previous
        self.transition_sum_products += current * previous
        self.observed_input_low = np.minimum(self.observed_input_low, previous)
        self.observed_input_high = np.maximum(self.observed_input_high, previous)
        # R имеет те же сингулярные числа, что и все накопленные входные строки.
        self.observed_input_qr = np.linalg.qr(np.vstack((self.observed_input_qr, previous)), mode="r")
        prior = np.diag(self.ideal_operator)
        xx = self.input_sum_squares
        coefficients = (self.transition_sum_products + DIAGONAL_RIDGE * prior) / (xx + DIAGONAL_RIDGE)
        coefficients = np.where(xx > INPUT_SINGULAR_VALUE_TOLERANCE ** 2, coefficients, prior)
        candidate = np.diag(np.clip(coefficients, 0.0, MAXIMUM_NOMINAL_COEFFICIENT))
        self.observed_operator = _stabilize_threat_dimensions(candidate, self.metric_names, self.step_seconds)
        (
            self.lyapunov_matrix,
            self.lyapunov_solver_iterations,
            self.lyapunov_solver_residual,
        ) = _discrete_lyapunov_matrix(self.observed_operator)
        self.operator_revision += 1
        return True


def apply_koopman_to_arbitrator(
    snapshot: dict[str, Any],
    koopman: dict[str, Any],
    *,
    model=None,
) -> None:
    """Сохранить прогноз и рекомендации; не создавать управляющих планов."""
    snapshot["koopman"] = koopman
    incident = snapshot["incident_forecast"] = koopman["incident_forecast"]
    arbitrator = snapshot.get("arbitrator", {})
    analysis = arbitrator.setdefault("analysis", {})
    analysis["koopman_residual"] = float(koopman["one_step_residual"])
    analysis["koopman_forecast_risk"] = float(koopman["forecast_risk_score"])
    analysis["koopman_operator_drift"] = float(koopman["operator_drift_norm"])
    analysis["koopman_spectral_radius"] = float(koopman["operator_spectral_radius"])
    analysis["koopman_operator_revision_used"] = int(koopman["operator_revision_used"])
    analysis["koopman_operator_revision_after_update"] = int(
        koopman["operator_revision_after_update"]
    )
    analysis["koopman_update_applied_for_next_step"] = bool(
        koopman["update_applied_for_next_step"]
    )
    analysis["prediction_horizon_seconds"] = koopman["maximum_forecast_horizon_seconds"]
    analysis["prediction_horizon_steps"] = len(incident["horizons"])
    horizons = incident["horizons"]
    analysis["prediction_window_end_seconds"] = horizons[-1]["target_time_seconds"] if horizons else None
    threat_proximity = koopman["threat_proximity"]
    analysis["gold_threat_minimum_distance_ms"] = float(
        threat_proximity.get("minimum_threat_to_gold_latency_ms", 0.0)
    )
    analysis["gold_threat_proximity_risk"] = float(
        threat_proximity["proximity_risk"]
    )
    analysis["route_hausdorff_distance_ms"] = float(
        koopman.get("route_hausdorff", {}).get("distance_ms", 0.0)
    )
    analysis["route_hausdorff_normalized"] = float(
        koopman.get("route_hausdorff", {}).get("normalized_distance", 0.0)
    )
    analysis["route_edge_jaccard_distance"] = float(
        koopman.get("route_hausdorff", {}).get("maximum_edge_jaccard_distance", 0.0)
    )
    analysis["route_latency_stretch_ratio"] = float(
        koopman.get("route_hausdorff", {}).get("maximum_latency_stretch_ratio", 1.0)
    )
    analysis["lyapunov_value"] = float(koopman["lyapunov_value"])
    analysis["lyapunov_delta"] = float(koopman["lyapunov_delta"])
    analysis["lyapunov_derivative_per_second"] = float(
        koopman.get("lyapunov_derivative_per_second", 0.0)
    )
    analysis["lyapunov_remap_pressure"] = float(
        koopman.get("lyapunov_remap_pressure", 0.0)
    )
    analysis["finite_time_energy_growth_rate_per_second"] = float(
        koopman.get("finite_time_energy_growth_rate_per_second", 0.0)
    )
    analysis["finite_time_lyapunov_exponent"] = analysis[
        "finite_time_energy_growth_rate_per_second"
    ]
    tensor_matrix_koopman = koopman.get("tensor_matrix_koopman", {})
    matrix_residual = float(tensor_matrix_koopman.get("one_step_residual", 0.0))
    matrix_maximum_residual = float(tensor_matrix_koopman.get("maximum_residual", 0.0))
    matrix_pressure = min(1.0, max(matrix_residual, matrix_maximum_residual * 0.25))
    analysis["kronecker_tensor_koopman_residual"] = matrix_residual
    analysis["kronecker_tensor_koopman_pressure"] = round(matrix_pressure, 6)

    predictive_pressure = float(koopman["protective_pressure"])
    stability_pressure = float(koopman.get("lyapunov_remap_pressure", 0.0))
    current_pressure = float(analysis.get("remap_pressure", 0.0))
    new_pressure = max(current_pressure, predictive_pressure, stability_pressure)
    # Историческое имя оси сохранено; значение описывает только диагностику.
    new_pressure = round(new_pressure, 6)
    analysis["remap_pressure"] = new_pressure
    attacks = snapshot.get("attacks", {})
    confirmed = incident["status"] == "issued"
    card = build_trigger_card(
        hausdorff=float(analysis.get("state_hausdorff", {}).get("normalized_distance", 0.0)),
        risk=float(koopman["forecast_risk_score"]), lyapunov_pressure=stability_pressure,
        decision_pressure=new_pressure, confirmed=confirmed,
        attack_kind=koopman["current_attack_kind"],
        # Точка входа в модель, особенно у отражённого трафика, не подтверждает источник.
        source_confirmed=False,
    )
    arbitrator["trigger_card"] = card
    without_energy = build_trigger_card(
        hausdorff=float(analysis.get("state_hausdorff", {}).get("normalized_distance", 0.0)),
        risk=float(koopman["forecast_risk_score"]), lyapunov_pressure=0.0,
        decision_pressure=max(current_pressure, predictive_pressure), confirmed=confirmed,
        attack_kind=card["attack_kind"], source_confirmed=False,
    )
    analysis["response_stage_without_lyapunov"] = without_energy["response_stage"]
    recommendation = dict(koopman["arbitrator_recommendation"])
    recommendation.update(
        action=card["action"], response_stage=card["response_stage"],
        attack_kind=card["attack_kind"],
        reason_ru=card["reason_ru"],
        target_ids=incident["target_ids"],
        forecast_window_start_seconds=horizons[0]["target_time_seconds"] if horizons else None,
        forecast_window_end_seconds=analysis["prediction_window_end_seconds"],
        risk_score=float(koopman["forecast_risk_score"]),
        probability_is_calibrated=False,
    )
    arbitrator["recommendation"] = recommendation
    if model is not None and confirmed:
        def advise(view, advice, pressure):
            game = evaluate_defense_game(
                model, target_ids=view["target_ids"], threat_pressure=pressure,
                matrix_koopman_pressure=matrix_pressure,
                sla_tiers=attacks.get("sla_restoration", {}).get("tiers"),
                target_objectives=view.get("target_objectives"),
                forecast_horizons=view["horizons"], classifications=view["interpretation"]["classifications"],
                horizon_seconds=analysis["prediction_horizon_seconds"],
            )
            view["game_theory"] = game
            _apply_game_recommendation(advice, game)

        advise(incident, recommendation, max(float(koopman["forecast_risk_score"]), new_pressure))
        arbitrator["game_theory"] = incident["game_theory"]
        cases = incident.get("cases", [])
        if len(cases) == 1:
            cases[0].update(recommendation=recommendation, game_theory=incident["game_theory"])
            return
        for case in cases:
            risk = case["consequence_pressure"]
            kind = "+".join(sorted({row["kind"] for row in case["interpretation"]["classifications"]}))
            advice = _recommendation(risk, kind, attack_state=attacks, incident_confirmed=True,
                                     lyapunov_remap_pressure=stability_pressure)
            trigger = build_trigger_card(
                hausdorff=float(analysis.get("state_hausdorff", {}).get("normalized_distance", 0.)),
                risk=risk, lyapunov_pressure=stability_pressure, decision_pressure=risk,
                confirmed=True, attack_kind=kind, source_confirmed=False,
            )
            advice.update(response_stage=trigger["response_stage"], attack_kind=kind, reason_ru=trigger["reason_ru"],
                          target_ids=case["target_ids"], risk_score=risk, probability_is_calibrated=False,
                          forecast_window_start_seconds=case["horizons"][0]["target_time_seconds"],
                          forecast_window_end_seconds=case["horizons"][-1]["target_time_seconds"])
            advise(case, advice, risk)
            case["recommendation"] = advice


def _apply_game_recommendation(recommendation: dict, game: dict) -> None:
    """Показать выбранную меру и расчёт SLA перед инструкциями по самой угрозе."""
    action = game["recommended_action"]
    priority = game["sla_priority"]
    grade = priority["first_at_risk"]
    grades = priority["by_grade"]
    order = priority["order"]
    if grade:
        observed = grades[grade]["observed_compliance"]
        basis = "наблюдаемого" if observed is not None and observed < 1 else "ожидаемого"
        lead = f"В первую очередь проверьте класс {grade.title()} из-за {basis} нарушения SLA."
    elif all(grades[g]["flow_count"] == 0 for g in order):
        lead = "На шаге выдачи ни в одном классе нет учтённых потоков."
    elif any(row["deficit"] is not None for row in grades.values()):
        lead = "По доступным данным нарушения SLA по классам не выявлены."
    else:
        lead = "Данных для оценки SLA по классам недостаточно."
    instruction = game["action_options"][action]["instruction_ru"]
    primary = f"{lead} {instruction}"
    higher_grades = order[:order.index(grade)] if grade else order
    missing = [g.title() for g in higher_grades if grades[g]["deficit"] is None and grades[g]["flow_count"] != 0]
    if missing:
        primary += " Уточните телеметрию SLA для " + ", ".join(missing) + "."
    steps = [primary]
    if grade:
        row = priority["by_grade"][grade]
        measurements = []
        for label, value in (("сейчас", row["observed_compliance"]),
                             ("минимум прогноза", row["forecast_minimum_compliance"])):
            if value is not None:
                pct = f"{value:.2%}"
                if value < 1 and pct == "100.00%":
                    pct = "менее 100%"
                measurements.append(f"{label} {pct}")
        horizon = row["forecast_minimum_horizon_seconds"]
        if row["forecast_minimum_compliance"] is not None and horizon is not None:
            measurements[-1] += f" через {horizon:g} с"
        if measurements:
            steps.append(f"Доля потоков класса {grade.title()}, выполнивших SLA, — " + ", ".join(measurements) + ".")
    gold_targets = priority.get("gold_path_target_ids", [])
    if gold_targets:
        review = f"Для контроля качества услуг Gold проверьте узлы {', '.join(gold_targets)}."
        steps.append(review)
        recommendation["gold_path_review_ru"] = review
    for plan_id in game["long_term_action_ids"]:
        plan = game["action_options"][plan_id]
        steps.append(f"План за пределами горизонта. {plan['instruction_ru']} "
                     f"Ориентир готовности после согласования — {plan['lead_time_seconds']:g} с модели.")
    recommendation.update(action=action, selection_mode=game["selection_mode"], sla_priority=priority,
                          source_confirmation_required=True, primary_action_ru=primary,
                          steps_ru=steps + recommendation["steps_ru"])


def _discrete_lyapunov_matrix(
    operator: np.ndarray,
    *,
    maximum_iterations: int = 32,
    tolerance: float = 1e-9,
) -> tuple[np.ndarray, int, float]:
    """Решить ``K.T P K - P = -I`` для устойчивой матрицы перехода.

    Для диагональной K каждая ось даёт P_ii = 1/(1 − K_ii²).
    Для связанной системы удвоение Смита суммирует вклады степеней K блоками.
    """
    dimension = int(operator.shape[0])
    if dimension == 0:
        return np.zeros_like(operator), 0, 0.0
    diagonal = np.diag(operator)
    if np.count_nonzero(operator) == np.count_nonzero(diagonal) and np.all(np.abs(diagonal) < 1):
        p = 1.0 / ((1.0 - diagonal) * (1.0 + diagonal))
        residual = np.linalg.norm(diagonal * p * diagonal - p + 1) / np.sqrt(dimension)
        return np.diag(p), 0, float(residual)
    identity = np.eye(dimension, dtype=float)
    power = operator.copy()
    matrix = identity.copy()
    iteration_count = 0
    convergence_scale = max(float(np.linalg.norm(identity, ord="fro")), 1.0)
    for iteration in range(1, maximum_iterations + 1):
        increment = power.T @ matrix @ power
        matrix += increment
        iteration_count = iteration
        if float(np.linalg.norm(increment, ord="fro")) <= tolerance * convergence_scale:
            break
        power = power @ power
    matrix = 0.5 * (matrix + matrix.T)
    residual_matrix = operator.T @ matrix @ operator - matrix + identity
    residual = float(np.linalg.norm(residual_matrix, ord="fro") / convergence_scale)
    return matrix, iteration_count, residual


def _lyapunov_state_energy(normalized_state: np.ndarray, matrix: np.ndarray) -> tuple[float, float]:
    """Вернуть сырое ``z.T P z`` и сопоставимое между размерностями значение."""
    if not normalized_state.size or not matrix.size or np.linalg.norm(normalized_state) <= 1e-15:
        return 0.0, 0.0
    raw = max(0.0, float(normalized_state.T @ matrix @ normalized_state))
    normalized = raw / max(float(np.trace(matrix)), 1e-12)
    return raw, normalized


def _finite_time_energy_growth_rate(previous: float, current: float, step_seconds: int) -> float:
    """Return logarithmic growth rate of quadratic Lyapunov energy.

    The factor 1/2 converts energy growth to an amplitude-like rate.  This is a
    useful closed-loop diagnostic, but deliberately is not called a maximal
    finite-time Lyapunov exponent of the nonlinear physical network.
    """
    if previous <= 1e-15 and current <= 1e-15:
        return 0.0
    epsilon = 1e-12
    interval = max(float(step_seconds), 1e-9)
    return float(np.log((max(current, 0.0) + epsilon) / (max(previous, 0.0) + epsilon)) / (2.0 * interval))


def _stabilize_threat_dimensions(operator: np.ndarray, metric_names: list[str], step_seconds: int) -> np.ndarray:
    """Свободная динамика: за 4 с остаётся 0,85² отклонения при любом разбиении времени."""
    stabilized = operator.copy()
    retention = THREAT_RETENTION_AT_TWO_SECONDS ** (step_seconds / 2)
    for index, name in enumerate(metric_names):
        if name in THREAT_METRICS:
            stabilized[index, :] = 0.0
            stabilized[index, index] = retention
    return stabilized


def _training_residual(operator: np.ndarray, normalized_training: np.ndarray) -> float:
    residuals = []
    for previous, current in zip(normalized_training[:-1], normalized_training[1:]):
        residuals.append(_rms(current - operator @ previous))
    return float(np.mean(residuals)) if residuals else 0.0


def _ideal_training_vectors(metric_names: list[str], reference: np.ndarray, scale: np.ndarray) -> np.ndarray:
    rows = []
    sample_count = 64
    domains = _physical_domains(metric_names)
    lower = [bounds["lower"] if bounds["lower"] is not None else -np.inf for bounds in domains.values()]
    upper = [bounds["upper"] if bounds["upper"] is not None else np.inf for bounds in domains.values()]
    for step in range(sample_count):
        phase = step / (sample_count - 1) * 4.0 * np.pi
        perturb = np.zeros_like(reference)
        if step == 0:
            rows.append(reference.copy())
            continue
        for index, name in enumerate(metric_names):
            # В исправной окрестности отсутствует наблюдаемая цель угрозы.
            if name in THREAT_METRICS or name == "L7.gold_threat_minimum_distance_ms.mean":
                continue
            # Разные частоты разделяют изменяемые номинальные координаты.
            harmonic = np.sin((1.0 + index * 0.17) * phase + index * 0.13)
            harmonic += 0.28 * np.cos((2.3 + index * 0.11) * phase + index * 0.07)
            if "sla_margin" in name or "stability_margin" in name:
                perturb[index] = 0.0048 * harmonic
            elif "cpu_load_percent" in name or "ram_load_percent" in name or "utilization" in name:
                perturb[index] = 0.0080 * harmonic
            elif "loss_probability" in name:
                perturb[index] = 0.0016 * harmonic
            elif "terrain_risk" in name:
                perturb[index] = 0.0008 * harmonic
            else:
                perturb[index] = 0.0024 * harmonic
        rows.append(np.clip(reference + perturb * scale, lower, upper))
    return np.vstack(rows)


def _scale_vector(metric_names: list[str], reference: np.ndarray) -> np.ndarray:
    scale = np.maximum(np.abs(reference), 1.0)
    overrides = {
        "OBS.legitimate_loss_ratio": 0.40,
        "OBS.legitimate_delivery_ratio": 0.40,
        "OBS.gold_sla_compliance_ratio": 0.40,
        "OBS.maximum_target_utilization_percent": 100.0,
        "OBS.suspicious_source_count": 1_600.0,
        "OBS.source_entropy_ratio": 1.0,
        "OBS.scan_rate_pps": 150_000.0,
        "OBS.traffic_acceleration_ratio": 1.0,
        "OBS.syn_backlog_growth_ratio": 1.0,
        "OBS.power_control_anomaly_ratio": 1.0,
        "OBS.power_voltage_sag_ratio": 0.25,
        "OBS.battery_discharge_rate_ratio": 1.0,
        "OBS.target_concentration_ratio": 1.0,
        "OBS.rerouted_gold_flow_count": 48.0,
        "OBS.rerouted_silver_flow_count": 60.0,
        "OBS.rerouted_bronze_flow_count": 372.0,
        "OBS.isolated_flow_count": 480.0,
        "OBS.service_failover_count": 480.0,
        "OBS.route_change_ratio": 1.0,
        "OBS.maximum_post_remap_utilization_percent": 100.0,
        "OBS.gold_delivery_ratio": 0.40,
        "OBS.silver_delivery_ratio": 0.40,
        "OBS.bronze_delivery_ratio": 0.40,
    }
    for index, name in enumerate(metric_names):
        if name in overrides:
            scale[index] = overrides[name]
        elif "loss_probability" in name:
            scale[index] = 0.005
        elif "cpu_load_percent" in name or "ram_load_percent" in name:
            scale[index] = 100.0
        elif "utilization" in name:
            scale[index] = 1.0
    return np.maximum(scale, 1e-9)


def _reference_context(
    model,
    *,
    metric_names: list[str],
    reference: np.ndarray,
    operator: np.ndarray,
    training_sample_count: int,
    training_rank: int,
    input_spectrum: dict[str, Any],
) -> dict[str, Any]:
    sla_counts: dict[str, int] = {}
    traffic_counts: dict[str, int] = {}
    role_counts: dict[str, int] = {}
    critical_count = 0
    tensor_count = 0
    for _, attrs in model.graph.nodes(data=True):
        role = attrs.get("role")
        if role:
            role_counts[role] = role_counts.get(role, 0) + 1
        if attrs.get("level") == "L1":
            sla = attrs.get("sla_grade", "unknown")
            traffic = attrs.get("traffic_kind", "unknown")
            sla_counts[sla] = sla_counts.get(sla, 0) + 1
            traffic_counts[traffic] = traffic_counts.get(traffic, 0) + 1
        if attrs.get("critical_protection", {}).get("is_critical"):
            critical_count += 1
        tensor_count += sum(
            1
            for value in attrs.values()
            if hasattr(value, "metric_index") and hasattr(value, "data")
        )
    for _, _, attrs in model.graph.edges(data=True):
        tensor_count += sum(
            1
            for value in attrs.values()
            if hasattr(value, "metric_index") and hasattr(value, "data")
        )
    signature_payload = {
        "metric_names": metric_names,
        "reference": np.round(reference, 9).tolist(),
        "ideal_operator": np.round(operator, 9).tolist(),
    }
    signature = hashlib.sha256(
        json.dumps(signature_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    spectral_radius = float(max(abs(np.linalg.eigvals(operator)))) if operator.size else 0.0
    return {
        "trained_on": "ideal_t0_neighbourhood",
        "training_mode": "synthetic_healthy_neighbourhood_dmd",
        "training_data_origin": "deterministic_synthetic_metric_neighbourhood",
        "operator_estimator": "constrained_diagonal_dmd_with_synthetic_prior",
        "synthetic_input_spectrum": {**input_spectrum, "sample_count": training_sample_count - 1},
        "physical_domains": _physical_domains(metric_names),
        "training_sample_count": training_sample_count,
        "training_rank": training_rank,
        "nominal_metric_count": sum(name not in THREAT_METRICS for name in metric_names),
        "state_metric_count": len(metric_names),
        "source_tensor_count": tensor_count,
        "t0_signature": signature,
        "t0_reference_distance": 0.0,
        "ideal_operator_spectral_radius": round(spectral_radius, 8),
        "reference_state": {
            name: round(float(reference[index]), 8)
            for index, name in enumerate(metric_names)
        },
        "subscriber_sla_counts": sla_counts,
        "traffic_kind_counts": traffic_counts,
        "role_counts": role_counts,
        "critical_node_count": critical_count,
    }


def _alert_level(risk: float) -> str:
    if risk >= 0.70:
        return "CRITICAL"
    if risk >= 0.35:
        return "WARNING"
    if risk >= 0.25:
        return "WATCH"
    return "NORMAL"


def _recommendation(
    risk: float,
    observed_kind: str,
    *,
    attack_state: dict[str, Any],
    incident_confirmed: bool,
    lyapunov_remap_pressure: float,
) -> dict[str, Any]:
    """Описать человеку проверку и возможные меры без исполнения в модели."""
    steps = []
    if incident_confirmed:
        steps.append("Проверьте показатели и журналы наблюдаемого узла. Сопоставьте соседние отсчёты.")
    primary_index = 0
    if incident_confirmed:
        specific_start = len(steps)
        if any(kind in observed_kind.split("+") for kind in ("dos", "ddos")):
            steps.append("Сверьте рост входящего трафика с журналами узла и подтвердите источник до решения об ограничении.")
        if "ddos" in observed_kind:
            steps.append("Согласуйте с оператором вышестоящей сети очистку атакующего трафика.")
        if "syn_flood" in observed_kind:
            steps.append("Проверьте очередь незавершённых соединений и настройки защиты SYN.")
        if "dns_flood" in observed_kind:
            steps.append("Проверьте частоту DNS-запросов и журнал службы; рассмотрите ограничения запросов после подтверждения источника.")
        if "dhcp_flood" in observed_kind:
            steps.append("Проверьте журнал выдачи адресов, загрузку службы DHCP и точки, на которых наблюдаются запросы.")
        if "application_flood" in observed_kind:
            steps.append("Проверьте тяжёлые запросы медиаприложения и загрузку процессора; рассмотрите лимиты дорогих операций после подтверждения источника.")
        if "brute_force" in observed_kind:
            steps.append("Проверьте ошибки входа; рассмотрите многофакторную аутентификацию и правила блокировки учётных записей.")
        if "power_attack" in observed_kind:
            steps.append("Проверьте журнал управления питанием, напряжение и запас энергии ИБП (источника бесперебойного питания).")
        for kind, instruction in {
            "bgp_hijack": "Сверьте происхождение префикса с RPKI (реестром полномочий на объявление адресов) и журналом маршрутизации.",
            "privilege_escalation": "Сверьте изменение привилегий с аудитом узла и разрешёнными действиями администратора.",
            "network_discovery": "Сопоставьте обращения к разным службам с расписанием разрешённых проверок.",
            "user_execution": "Сопоставьте время запуска процесса и рост загрузки CPU с действиями пользователя.",
            "exfiltration": "Проверьте объём исходящего потока, назначение и связь с известным каналом управления.",
            "mobile_network_dos": "Сравните доступность мобильного абонента с соседними линиями и картой покрытия.",
        }.items():
            if kind in observed_kind.split("+"):
                steps.append(instruction)
        primary_index = specific_start if len(steps) > specific_start else specific_start - 1
        steps.append("Подтвердите источник по журналам до решения об ограничении доступа; решение и выполнение остаются за человеком.")
    if lyapunov_remap_pressure > 0.0:
        steps.append("Проверьте рост отклонения состояния по Ляпунову на следующих наблюдениях.")
    if not steps:
        steps.append("Продолжайте штатное наблюдение за качеством услуг.")
    return {
        "decision": "review_threat" if incident_confirmed else "observe",
        "decision_pressure": round(max(risk, lyapunov_remap_pressure), 6),
        "execution_mode": "human_only",
        "requires_human_action": incident_confirmed,
        "primary_action_ru": steps[primary_index],
        "steps_ru": steps,
        "sla_priority_order": list(SLA_PRIORITY_ORDER),
        "sla_observation": _sla_restoration_plan(attack_state),
    }


def _sla_restoration_plan(attack_state: dict[str, Any]) -> dict[str, Any]:
    current_tiers = {
        item.get("sla_grade"): item
        for item in attack_state.get("sla_restoration", {}).get("tiers", [])
    }
    tiers = []
    actions = {
        "gold": "review_gold_first",
        "silver": "review_silver_after_gold",
        "bronze": "review_bronze_after_higher_priorities",
    }
    for priority, grade in enumerate(SLA_PRIORITY_ORDER, start=1):
        current = current_tiers.get(grade, {})
        tiers.append(
            {
                "priority": priority,
                "sla_grade": grade,
                "action": actions[grade],
                "flow_count": sla_flow_count(current.get("flow_count")),
                "affected_flow_count": sla_flow_count(current.get("affected_flow_count")),
                "sla_compliant_flow_count": sla_flow_count(current.get("sla_compliant_flow_count")),
            }
        )
    return {
        "policy": "human_review_in_sla_priority_order",
        "order": list(SLA_PRIORITY_ORDER),
        "tiers": tiers,
    }


def _top_residuals(metric_names: list[str], residual_vector: np.ndarray, limit: int = 5) -> list[dict[str, Any]]:
    if not residual_vector.size:
        return []
    indices = np.argsort(np.abs(residual_vector))[::-1][:limit]
    return [
        {"metric": metric_names[int(index)], "normalized_residual": round(float(residual_vector[int(index)]), 6)}
        for index in indices
        if abs(float(residual_vector[int(index)])) > 1e-9
    ]


def _operator_drift(observed: np.ndarray, ideal: np.ndarray) -> float:
    return float(
        np.linalg.norm(observed - ideal, ord="fro")
        / max(float(np.linalg.norm(ideal, ord="fro")), 1e-9)
    )


def _matrix_fingerprint(matrix: np.ndarray) -> str:
    return hashlib.sha256(np.round(matrix, 10).tobytes()).hexdigest()


def _rms(vector: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(vector)))) if vector.size else 0.0
