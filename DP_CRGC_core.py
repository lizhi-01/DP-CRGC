from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence
import math
import numpy as np


_EPS = np.finfo(float).eps
_GROUPS = ("L", "M", "H")


def _finite(x, name):
    a = np.asarray(x, dtype=float)
    if not np.all(np.isfinite(a)):
        raise ValueError(f"{name} must contain finite values.")
    return a


def _positive_int(x, name):
    if isinstance(x, (bool, np.bool_)) or not isinstance(x, (int, np.integer)) or x < 1:
        raise ValueError(f"{name} must be a positive integer.")
    return int(x)


def _positive(x, name):
    if not math.isfinite(x) or x <= 0:
        raise ValueError(f"{name} must be positive and finite.")


def _nonnegative(x, name):
    if not math.isfinite(x) or x < 0:
        raise ValueError(f"{name} must be nonnegative and finite.")


def _normalize(values):
    a = _finite(values, "weights")
    if a.ndim != 1 or a.size == 0 or np.any(a < 0):
        raise ValueError("Expected a nonempty nonnegative weight vector.")
    total = float(a.sum())
    return a / total if total > 0 else np.full(a.size, 1 / a.size)


def _three_weights(values, name):
    a = _finite(values, name)
    if a.shape != (3,) or np.any(a < 0) or a.sum() <= 0:
        raise ValueError(f"{name} must contain three nonnegative, nonzero-total weights.")
    return _normalize(a)


def _client_ids(ids, n_clients):
    a = np.asarray(ids)
    if a.ndim != 1 or a.size == 0 or a.dtype.kind not in "iu":
        raise ValueError("Expected a nonempty sequence of integer client IDs.")
    if np.any(a < 0) or np.any(a >= n_clients) or np.unique(a).size != a.size:
        raise ValueError("Client IDs must be unique and within the population.")
    return a.astype(int)


def metadata_from_protected_counts(
    protected_counts: np.ndarray, *, zero_size_fallback: float
) -> tuple[np.ndarray, np.ndarray]:
    _positive(zero_size_fallback, "zero_size_fallback")
    counts = _finite(protected_counts, "protected_counts")
    if counts.ndim != 2 or min(counts.shape) < 1:
        raise ValueError("Expected a nonempty client-by-class matrix.")
    counts = np.maximum(counts, 0)
    totals = counts.sum(axis=1)
    distributions = np.full_like(counts, 1 / counts.shape[1])
    np.divide(counts, totals[:, None], out=distributions, where=totals[:, None] > 0)
    sizes = np.where(totals > 0, totals, zero_size_fallback)
    return distributions, sizes


@dataclass(frozen=True)
class RCSConfig:
    n_clusters: int
    kmeans_max_iterations: int
    clients_per_round: int
    total_rounds: int
    quota_weights: tuple[float, float, float]
    score_start: tuple[float, float, float]
    score_end: tuple[float, float, float]
    representativeness_bandwidth: float
    freshness_tau: float
    frequency_gamma: float
    score_ratio_min: float
    score_ratio_max: float
    score_ratio_beta: float
    score_ratio_midpoint: float

    def __post_init__(self):
        for name in ("n_clusters", "kmeans_max_iterations", "clients_per_round", "total_rounds"):
            _positive_int(getattr(self, name), name)
        for name in ("quota_weights", "score_start", "score_end"):
            _three_weights(getattr(self, name), name)
        _positive(self.representativeness_bandwidth, "representativeness_bandwidth")
        _positive(self.freshness_tau, "freshness_tau")
        _nonnegative(self.frequency_gamma, "frequency_gamma")
        _positive(self.score_ratio_beta, "score_ratio_beta")
        if not (0 <= self.score_ratio_min <= self.score_ratio_max <= 1):
            raise ValueError("score_ratio bounds must be ordered within [0, 1].")
        if not 0 <= self.score_ratio_midpoint <= 1:
            raise ValueError("score_ratio_midpoint must be within [0, 1].")


def _kmeans(profiles, k, max_iterations, rng):
    n_clients = len(profiles)
    centers = profiles[rng.choice(n_clients, k, replace=False)].copy()
    labels = np.full(n_clients, -1, dtype=int)
    for _ in range(max_iterations):
        distances = ((profiles[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
        assigned = distances.argmin(axis=1)
        if np.array_equal(assigned, labels):
            break
        labels = assigned
        for j in range(k):
            members = profiles[labels == j]
            centers[j] = members.mean(axis=0) if len(members) else profiles[rng.integers(n_clients)]
    return tuple(np.flatnonzero(labels == j) for j in range(k) if np.any(labels == j))


def allocate_integer_quotas(
    importance: Sequence[float], cluster_sizes: Sequence[int], clients_per_round: int
) -> np.ndarray:
    m = _positive_int(clients_per_round, "clients_per_round")
    sizes = np.asarray(cluster_sizes)
    if sizes.ndim != 1 or sizes.size == 0 or sizes.dtype.kind not in "iu" or np.any(sizes <= 0):
        raise ValueError("cluster_sizes must be a nonempty vector of positive integers.")
    sizes = sizes.astype(int)
    if m > int(sizes.sum()):
        raise ValueError("The sampling budget exceeds the cluster capacities.")
    a = _normalize(importance)
    if a.shape != sizes.shape:
        raise ValueError("importance and cluster_sizes must have the same length.")
    raw = m * a
    lower = 1 if m >= sizes.size else 0
    quotas = np.maximum(np.minimum(np.floor(raw).astype(int), sizes), lower)
    while quotas.sum() > m:
        eligible = np.flatnonzero(quotas > lower)
        j = eligible[np.argmax((quotas - raw)[eligible])]
        quotas[j] -= 1
    while quotas.sum() < m:
        eligible = np.flatnonzero(quotas < sizes)
        j = eligible[np.argmax((raw - quotas)[eligible])]
        quotas[j] += 1
    if int(quotas.sum()) != m or np.any(quotas < 0) or np.any(quotas > sizes):
        raise RuntimeError("Integer quota allocation failed.")
    return quotas


class ReliabilityClusteredSampler:

    def __init__(
        self, protected_distributions: np.ndarray, protected_sizes: np.ndarray,
        config: RCSConfig, *, rng: np.random.Generator
    ):
        p = _finite(protected_distributions, "protected_distributions")
        sizes = _finite(protected_sizes, "protected_sizes")
        if p.ndim != 2 or min(p.shape) < 1 or np.any(p < 0):
            raise ValueError("Expected a nonnegative client-by-class matrix.")
        if sizes.shape != (len(p),) or np.any(sizes <= 0):
            raise ValueError("Provide one positive protected sample size per client.")
        if np.any(p.sum(axis=1) <= 0):
            raise ValueError("Each label distribution must have positive total mass.")
        if config.clients_per_round > len(p) or config.n_clusters > len(p):
            raise ValueError("Sampling or clustering budget exceeds the client population.")
        if not isinstance(rng, np.random.Generator):
            raise TypeError("rng must be a caller-supplied NumPy Generator.")

        self.config = config
        self.n_clients = len(p)
        self._rng = rng
        p = p / p.sum(axis=1, keepdims=True)
        self._groups = _kmeans(p, config.n_clusters, config.kmeans_max_iterations, rng)
        rel = np.log1p(sizes)
        rel /= rel.max()
        self._representativeness = np.zeros(self.n_clients, dtype=float)
        entropy, reliability = [], []
        for members in self._groups:
            center = p[members].mean(axis=0)
            nonzero = center > 0
            entropy.append(-np.sum(center[nonzero] * np.log(center[nonzero])))
            reliability.append(rel[members].mean())
            dist_sq = ((p[members] - center) ** 2).sum(axis=1)
            self._representativeness[members] = rel[members] * np.exp(
                -dist_sq / (2 * config.representativeness_bandwidth ** 2)
            )
        capacities = np.array([len(g) for g in self._groups], dtype=int)
        components = np.stack([
            _normalize(capacities),
            _normalize(np.maximum(entropy, 0)),
            _normalize(reliability),
        ])
        importance = _three_weights(config.quota_weights, "quota_weights") @ components
        self._quotas = allocate_integer_quotas(importance, capacities, config.clients_per_round)
        self._score_start = _finite(config.score_start, "score_start")
        self._score_end = _finite(config.score_end, "score_end")
        self._participation_counts = np.zeros(self.n_clients, dtype=int)
        self._last_selected = np.zeros(self.n_clients, dtype=int)
        self._completed_rounds = 0

    @property
    def cluster_members(self):
        return tuple(g.copy() for g in self._groups)

    @property
    def quotas(self):
        return self._quotas.copy()

    @property
    def participation_counts(self):
        return self._participation_counts.copy()

    def select(self) -> np.ndarray:
        t = self._completed_rounds + 1
        c = self.config
        if t > c.total_rounds:
            raise RuntimeError("The configured number of rounds has been reached.")
        w = _normalize(self._score_start + (self._score_end - self._score_start) * t / c.total_rounds)


        freshness = np.ones(self.n_clients, dtype=float)
        seen = self._last_selected > 0
        freshness[seen] = -np.expm1(-(t - self._last_selected[seen]) / c.freshness_tau)
        frequency = (self._participation_counts / (t - 1)) if t > 1 else np.zeros(self.n_clients)
        penalty = np.log1p(c.frequency_gamma * frequency)
        scores = w[0] * self._representativeness + w[1] * freshness - w[2] * penalty

        chosen = []
        for members, quota in zip(self._groups, self._quotas):
            q = int(quota)
            rate = q / len(members)

            z = c.score_ratio_beta * (rate - c.score_ratio_midpoint)
            s = math.exp(-abs(z))
            logistic = s / (1 + s) if z >= 0 else 1 / (1 + s)
            pi = c.score_ratio_min + (c.score_ratio_max - c.score_ratio_min) * logistic
            n_scored = min(q, math.floor(pi * q))
            tie_break = self._rng.random(len(members))
            ranked = members[np.lexsort((-tie_break, -scores[members]))]
            chosen.extend(ranked[:n_scored].tolist())
            if q > n_scored:
                chosen.extend(self._rng.choice(ranked[n_scored:], q - n_scored, replace=False).tolist())

        result = np.asarray(chosen, dtype=int)
        self._rng.shuffle(result)
        if len(result) != c.clients_per_round or len(np.unique(result)) != len(result):
            raise RuntimeError("Selection did not meet the sampling budget.")
        self._participation_counts[result] += 1
        self._last_selected[result] = t
        self._completed_rounds = t
        return result


@dataclass(frozen=True)
class G2Config:
    initial_base: float
    initial_gap: float
    initial_smoothed_pressure: float
    base_min: float
    base_max: float
    gap_min: float
    gap_max: float
    lower_quantile: float
    upper_quantile: float
    norm_ema: float
    pressure_ema: float
    target_pressure: float
    target_heterogeneity: float
    base_gain: float
    gap_gain: float
    pressure_gate_scale: float

    def __post_init__(self):
        if not (0 < self.base_min <= self.initial_base <= self.base_max < math.inf):
            raise ValueError("Invalid base threshold initialization or projection bounds.")
        if not (0 <= self.gap_min <= self.initial_gap <= self.gap_max < 1):
            raise ValueError("Invalid gap initialization or projection bounds.")
        if not 0 <= self.lower_quantile <= self.upper_quantile <= 1:
            raise ValueError("Quantiles must be ordered within [0, 1].")
        for name in ("norm_ema", "pressure_ema"):
            if not 0 <= getattr(self, name) < 1:
                raise ValueError(f"{name} must be within [0, 1).")
        for name in ("initial_smoothed_pressure", "target_pressure"):
            if not 0 <= getattr(self, name) <= 1:
                raise ValueError(f"{name} must be within [0, 1].")
        for name in ("target_heterogeneity", "base_gain", "gap_gain"):
            _nonnegative(getattr(self, name), name)
        _positive(self.pressure_gate_scale, "pressure_gate_scale")


@dataclass(frozen=True)
class RoundClippingPlan:
    groups: dict[int, str]
    thresholds: dict[int, float]
    lower_norm_quantile: float
    upper_norm_quantile: float


@dataclass(frozen=True)
class ControllerDiagnostics:
    pressure: float
    smoothed_pressure: float
    group_counts: dict[str, int]
    group_pressures: dict[str, float | None]
    group_mean_norms: dict[str, float | None]
    heterogeneity: float | None
    pressure_gap: float | None
    gate: float | None
    next_base: float
    next_gap: float


class GroupwiseDynamicClipper:

    def __init__(self, n_clients: int, config: G2Config):
        self.n_clients = _positive_int(n_clients, "n_clients")
        self.config = config
        self._ema_norms = np.zeros(self.n_clients, dtype=float)
        self._seen = np.zeros(self.n_clients, dtype=bool)
        self._base = float(config.initial_base)
        self._gap = float(config.initial_gap)
        self._pressure_ema = float(config.initial_smoothed_pressure)
        self._pending_groups: dict[int, str] | None = None

    @property
    def base(self):
        return self._base

    @property
    def gap(self):
        return self._gap

    @property
    def ema_norms(self):
        return self._ema_norms.copy()

    def begin_round(self, selected: Sequence[int]) -> RoundClippingPlan:
        if self._pending_groups is not None:
            raise RuntimeError("Finish the pending round before beginning another.")
        ids = _client_ids(selected, self.n_clients)
        lo, hi = np.quantile(
            self._ema_norms[ids],
            [self.config.lower_quantile, self.config.upper_quantile],
            method="linear",
        )
        group_thresholds = {
            "L": self._base * (1 - self._gap),
            "M": self._base,
            "H": self._base * (1 + self._gap),
        }
        assignments = {}
        for client in ids:
            i = int(client)
            if not self._seen[i]:
                group = "M"
            elif self._ema_norms[i] <= lo:
                group = "L"
            elif self._ema_norms[i] <= hi:
                group = "M"
            else:
                group = "H"
            assignments[i] = group
        self._pending_groups = assignments.copy()
        return RoundClippingPlan(
            assignments, {i: group_thresholds[g] for i, g in assignments.items()},
            float(lo), float(hi)
        )

    def end_round(
        self, *, protected_update_norms: Mapping[int, float],
        protected_clip_counts: Mapping[int, float],
        public_evaluation_counts: Mapping[int, float],
    ) -> ControllerDiagnostics:
        if self._pending_groups is None:
            raise RuntimeError("Call begin_round before end_round.")
        assignments = self._pending_groups
        ids = np.asarray(list(assignments), dtype=int)
        mappings = (
            (protected_update_norms, "protected_update_norms"),
            (protected_clip_counts, "protected_clip_counts"),
            (public_evaluation_counts, "public_evaluation_counts"),
        )
        arrays = []
        for values, name in mappings:
            if set(values) != set(assignments):
                raise ValueError(f"{name} must contain exactly the pending clients.")
            a = _finite([values[i] for i in ids], name)
            if a.shape != ids.shape:
                raise ValueError(f"{name} must contain one scalar per client.")
            arrays.append(a)
        norms, counts, denominators = arrays
        if np.any(norms < 0) or np.any(denominators <= 0):
            raise ValueError("Update norms must be nonnegative and public denominators positive.")

        c = self.config
        next_norms = self._ema_norms.copy()
        next_norms[ids] = np.where(
            self._seen[ids], c.norm_ema * next_norms[ids] + (1 - c.norm_ema) * norms, norms
        )
        labels = np.asarray([assignments[int(i)] for i in ids])
        pressure = float(np.clip(counts.sum() / denominators.sum(), 0, 1))
        smoothed = c.pressure_ema * self._pressure_ema + (1 - c.pressure_ema) * pressure


        log_base = np.clip(
            math.log(self._base) + c.base_gain * (smoothed - c.target_pressure),
            math.log(c.base_min), math.log(c.base_max),
        )
        next_base = float(np.clip(math.exp(log_base), c.base_min, c.base_max))

        group_counts, group_pressures, group_means = {}, {}, {}
        for group in _GROUPS:
            mask = labels == group
            group_counts[group] = int(mask.sum())
            group_pressures[group] = (
                float(np.clip(counts[mask].sum() / denominators[mask].sum(), 0, 1))
                if mask.any() else None
            )
            group_means[group] = float(next_norms[ids[mask]].mean()) if mask.any() else None

        next_gap = self._gap
        heterogeneity = pressure_gap = gate = None
        if all(group_counts.values()):
            means = np.asarray([group_means[g] for g in _GROUPS], dtype=float)
            heterogeneity = float(means.std() / (means.mean() + _EPS))
            pressure_gap = group_pressures["H"] - group_pressures["L"]
            gate = max(0., 1 - abs(pressure_gap) / c.pressure_gate_scale)
            next_gap = float(np.clip(
                self._gap + c.gap_gain * math.tanh(heterogeneity - c.target_heterogeneity) * gate,
                c.gap_min, c.gap_max,
            ))

        self._ema_norms = next_norms
        self._seen[ids] = True
        self._base, self._gap, self._pressure_ema = next_base, next_gap, float(smoothed)
        self._pending_groups = None
        return ControllerDiagnostics(
            pressure, float(smoothed), group_counts, group_pressures, group_means,
            heterogeneity, pressure_gap, gate, next_base, next_gap,
        )
