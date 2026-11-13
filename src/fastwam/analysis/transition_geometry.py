"""Numerical diagnostics for frozen WAN feature geometry.

All functions operate on collected NumPy arrays. They neither import a model
nor update model parameters.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from itertools import combinations
from typing import Any, Optional

import numpy as np


_EPS = np.finfo(np.float64).eps


@dataclass(frozen=True)
class SVDResult:
    mean: np.ndarray
    components: np.ndarray
    singular_values: np.ndarray
    explained_variance_ratio: np.ndarray

    @property
    def rank(self) -> int:
        return int(self.components.shape[0])


@dataclass(frozen=True)
class LinearProjection:
    mean: np.ndarray
    matrix: np.ndarray
    output_mean: np.ndarray
    output_scale: np.ndarray


def _as_2d(values: np.ndarray, name: str) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 2:
        raise ValueError(f"{name} must be [N,D], got {values.shape}.")
    if values.shape[0] < 2 or values.shape[1] < 1:
        raise ValueError(f"{name} must contain at least two samples and one feature, got {values.shape}.")
    if not np.isfinite(values).all():
        raise ValueError(f"{name} contains non-finite values.")
    return values


def randomized_svd(
    values: np.ndarray,
    *,
    rank: Optional[int] = None,
    oversample: int = 8,
    n_iter: int = 2,
    seed: int = 0,
) -> SVDResult:
    """Fit centered randomized SVD without an extra full-SVD variance pass."""
    x = _as_2d(values, "values")
    mean = x.mean(axis=0, keepdims=True)
    centered = x - mean
    max_rank = min(centered.shape)
    target_rank = max_rank if rank is None else min(max(1, int(rank)), max_rank)
    if target_rank == max_rank or max(centered.shape) <= 4 * target_rank:
        _, all_singular_values, vt = np.linalg.svd(centered, full_matrices=False)
        components = vt[:target_rank]
        singular_values = all_singular_values[:target_rank]
    else:
        sketch_rank = min(max_rank, target_rank + max(0, int(oversample)))
        rng = np.random.default_rng(seed)
        y = centered @ rng.standard_normal((centered.shape[1], sketch_rank))
        for _ in range(max(0, int(n_iter))):
            y = centered @ (centered.T @ y)
        q, _ = np.linalg.qr(y, mode="reduced")
        _, all_singular_values, vt = np.linalg.svd(q.T @ centered, full_matrices=False)
        components = vt[:target_rank]
        singular_values = all_singular_values[:target_rank]
    total_power = float(np.sum(np.square(centered)))
    ratio = np.square(singular_values) / max(total_power, _EPS)
    return SVDResult(
        mean=mean.reshape(-1),
        components=components,
        singular_values=singular_values,
        explained_variance_ratio=ratio,
    )


def effective_rank(svd: SVDResult, threshold: float = 0.95) -> int:
    """Return k for a variance threshold, or rank+1 when the SVD was truncated."""
    if not 0.0 < float(threshold) <= 1.0:
        raise ValueError(f"threshold must be in (0,1], got {threshold}.")
    return int(np.searchsorted(np.cumsum(svd.explained_variance_ratio), threshold, side="left") + 1)


def participation_ratio(values: np.ndarray) -> float:
    x = _as_2d(values, "values")
    singular_values = np.linalg.svd(x - x.mean(axis=0, keepdims=True), compute_uv=False)
    power = np.square(singular_values)
    return float(np.square(power.sum()) / max(np.square(power).sum(), _EPS))


def orthonormal_basis(values: np.ndarray, *, rank: int = 16, seed: int = 0) -> np.ndarray:
    return randomized_svd(values, rank=rank, seed=seed).components.T


def residualize(values: np.ndarray, nuisance_basis: np.ndarray) -> np.ndarray:
    values = _as_2d(values, "values")
    basis = np.asarray(nuisance_basis, dtype=np.float64)
    if basis.ndim != 2 or basis.shape[0] != values.shape[1]:
        raise ValueError(f"nuisance_basis must be [D,K] with D={values.shape[1]}, got {basis.shape}.")
    if basis.shape[1] == 0:
        return values.copy()
    q, _ = np.linalg.qr(basis, mode="reduced")
    return values - (values @ q) @ q.T


def principal_angles(left_basis: np.ndarray, right_basis: np.ndarray) -> np.ndarray:
    left = np.asarray(left_basis, dtype=np.float64)
    right = np.asarray(right_basis, dtype=np.float64)
    if left.ndim != 2 or right.ndim != 2 or left.shape[0] != right.shape[0]:
        raise ValueError("Principal-angle bases must be [D,K] with the same D.")
    q_left, _ = np.linalg.qr(left, mode="reduced")
    q_right, _ = np.linalg.qr(right, mode="reduced")
    cosines = np.linalg.svd(q_left.T @ q_right, compute_uv=False)
    return np.arccos(np.clip(cosines, 0.0, 1.0))


def principal_angle_overlap(left_basis: np.ndarray, right_basis: np.ndarray) -> float:
    angles = principal_angles(left_basis, right_basis)
    return float(np.mean(np.square(np.cos(angles)))) if angles.size else float("nan")


def cosine_distance(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    left = np.asarray(left, dtype=np.float64)
    right = np.asarray(right, dtype=np.float64)
    if left.shape != right.shape:
        try:
            left, right = np.broadcast_arrays(left, right)
        except ValueError as error:
            raise ValueError(f"Distance operands cannot broadcast: {left.shape} and {right.shape}.") from error
    numerator = np.sum(left * right, axis=-1)
    denominator = np.linalg.norm(left, axis=-1) * np.linalg.norm(right, axis=-1)
    cosine = numerator / np.maximum(denominator, _EPS)
    both_zero = (np.linalg.norm(left, axis=-1) <= _EPS) & (np.linalg.norm(right, axis=-1) <= _EPS)
    return np.where(both_zero, 0.0, 1.0 - cosine)


def _pairwise_distances(values: np.ndarray, pairs: Iterable[tuple[int, int]]) -> np.ndarray:
    distances = [float(cosine_distance(values[i], values[j])) for i, j in pairs]
    return np.asarray(distances, dtype=np.float64)


def _group_pairs(indices: Sequence[int]) -> list[tuple[int, int]]:
    return list(combinations([int(index) for index in indices], 2))


def contrast_pairs(
    *,
    base_ids: Sequence[Any],
    transition_ids: Sequence[Any],
    background_ids: Sequence[Any],
) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    """Return different-transition/same-background and same-transition/different-background pairs."""
    if not (len(base_ids) == len(transition_ids) == len(background_ids)):
        raise ValueError("Pair metadata arrays must have equal length.")
    by_background: dict[tuple[Any, Any], list[int]] = defaultdict(list)
    by_transition: dict[tuple[Any, Any], list[int]] = defaultdict(list)
    for index, (base, transition, background) in enumerate(zip(base_ids, transition_ids, background_ids)):
        by_background[(base, background)].append(index)
        by_transition[(base, transition)].append(index)
    transition_pairs = [
        pair
        for indices in by_background.values()
        for pair in _group_pairs(indices)
        if transition_ids[pair[0]] != transition_ids[pair[1]]
    ]
    background_pairs = [
        pair
        for indices in by_transition.values()
        for pair in _group_pairs(indices)
        if background_ids[pair[0]] != background_ids[pair[1]]
    ]
    return transition_pairs, background_pairs


def contrast_matrix(values: np.ndarray, pairs: Sequence[tuple[int, int]]) -> np.ndarray:
    values = _as_2d(values, "values")
    if not pairs:
        raise ValueError("At least one matched contrast pair is required.")
    return np.stack([values[right] - values[left] for left, right in pairs])


def tnr(
    values: np.ndarray,
    *,
    base_ids: Sequence[Any],
    transition_ids: Sequence[Any],
    background_ids: Sequence[Any],
) -> dict[str, float]:
    values = _as_2d(values, "values")
    transition_pairs, background_pairs = contrast_pairs(
        base_ids=base_ids,
        transition_ids=transition_ids,
        background_ids=background_ids,
    )
    transition_distance = _pairwise_distances(values, transition_pairs)
    background_distance = _pairwise_distances(values, background_pairs)
    transition_median = float(np.median(transition_distance)) if transition_distance.size else float("nan")
    background_median = float(np.median(background_distance)) if background_distance.size else float("nan")
    ratio = transition_median / max(background_median, _EPS)
    return {
        "transition_median": transition_median,
        "background_median": background_median,
        "tnr": float(ratio),
        "transition_pair_count": float(transition_distance.size),
        "background_pair_count": float(background_distance.size),
    }


def raw_and_residualized_tnr(
    values: np.ndarray,
    *,
    base_ids: Sequence[Any],
    transition_ids: Sequence[Any],
    background_ids: Sequence[Any],
    background_rank: int = 16,
    seed: int = 0,
) -> dict[str, Any]:
    """Fit U_b from matched background contrasts and keep raw/residualized results separate."""
    values = _as_2d(values, "values")
    _, background_pairs = contrast_pairs(
        base_ids=base_ids,
        transition_ids=transition_ids,
        background_ids=background_ids,
    )
    background_basis = orthonormal_basis(
        contrast_matrix(values, background_pairs),
        rank=min(int(background_rank), len(background_pairs), values.shape[1]),
        seed=seed,
    )
    residualized = residualize(values, background_basis)
    raw_result = tnr(
        values,
        base_ids=base_ids,
        transition_ids=transition_ids,
        background_ids=background_ids,
    )
    residual_result = tnr(
        residualized,
        base_ids=base_ids,
        transition_ids=transition_ids,
        background_ids=background_ids,
    )
    return {
        "raw": raw_result,
        "residualized": residual_result,
        "delta_tnr": float(residual_result["tnr"] - raw_result["tnr"]),
        "background_basis": background_basis,
        "residualized_values": residualized,
    }


def covariance_decomposition(
    values: np.ndarray,
    *,
    state_ids: Sequence[Any],
    background_ids: Sequence[Any],
    seed_ids: Sequence[Any],
) -> dict[str, np.ndarray]:
    """Compute E_b Cov_s(E_seed z), E_s,b Cov_seed(z), and E_s Cov_b(E_seed z)."""
    values = _as_2d(values, "values")
    if not (len(state_ids) == len(background_ids) == len(seed_ids) == values.shape[0]):
        raise ValueError("Covariance metadata arrays must match values row count.")

    grouped: dict[tuple[Any, Any, Any], list[np.ndarray]] = defaultdict(list)
    for row, state, background, seed in zip(values, state_ids, background_ids, seed_ids):
        grouped[(state, background, seed)].append(row)
    cell_means = {key: np.mean(rows, axis=0) for key, rows in grouped.items()}

    by_state_background: dict[tuple[Any, Any], list[np.ndarray]] = defaultdict(list)
    for (state, background, _seed), row in cell_means.items():
        by_state_background[(state, background)].append(row)

    seed_covariances = [_covariance(rows) for rows in by_state_background.values() if len(rows) > 1]
    seed_means = {key: np.mean(rows, axis=0) for key, rows in by_state_background.items()}

    state_means_by_background: dict[Any, list[np.ndarray]] = defaultdict(list)
    background_means_by_state: dict[Any, list[np.ndarray]] = defaultdict(list)
    for (state, background), row in seed_means.items():
        state_means_by_background[background].append(row)
        background_means_by_state[state].append(row)

    state_covariances = [_covariance(rows) for rows in state_means_by_background.values() if len(rows) > 1]
    background_covariances = [_covariance(rows) for rows in background_means_by_state.values() if len(rows) > 1]
    dimension = values.shape[1]
    return {
        "state": _mean_covariances(state_covariances, dimension),
        "seed": _mean_covariances(seed_covariances, dimension),
        "background": _mean_covariances(background_covariances, dimension),
    }


def _covariance(rows: Sequence[np.ndarray]) -> np.ndarray:
    stacked = np.stack(rows)
    centered = stacked - stacked.mean(axis=0, keepdims=True)
    return centered.T @ centered / float(stacked.shape[0] - 1)


def _mean_covariances(covariances: Sequence[np.ndarray], dimension: int) -> np.ndarray:
    if not covariances:
        return np.zeros((dimension, dimension), dtype=np.float64)
    return np.mean(np.stack(covariances), axis=0)


def projection_ratio(
    covariance: np.ndarray,
    transition_basis: np.ndarray,
    background_basis: np.ndarray,
    *,
    epsilon: float = 1e-12,
) -> dict[str, float]:
    covariance = np.asarray(covariance, dtype=np.float64)
    transition_basis = np.asarray(transition_basis, dtype=np.float64)
    background_basis = np.asarray(background_basis, dtype=np.float64)
    if covariance.ndim != 2 or covariance.shape[0] != covariance.shape[1]:
        raise ValueError(f"covariance must be square, got {covariance.shape}.")
    if transition_basis.ndim != 2 or transition_basis.shape[0] != covariance.shape[0]:
        raise ValueError("transition_basis dimension does not match covariance.")
    if background_basis.ndim != 2 or background_basis.shape[0] != covariance.shape[0]:
        raise ValueError("background_basis dimension does not match covariance.")
    transition_q, _ = np.linalg.qr(transition_basis, mode="reduced")
    background_q, _ = np.linalg.qr(background_basis, mode="reduced")
    transition = float(np.trace(transition_q.T @ covariance @ transition_q))
    background = float(np.trace(background_q.T @ covariance @ background_q))
    total = max(float(np.trace(covariance)), epsilon)
    return {
        "transition_projection": transition / total,
        "background_projection": background / total,
        "par": transition / max(background, epsilon),
    }


def fit_linear_projection(values: np.ndarray, *, output_dim: int = 128, seed: int = 0) -> LinearProjection:
    """Fit a deterministic random projection and train-only output normalization."""
    values = _as_2d(values, "values")
    output_dim = int(output_dim)
    if output_dim <= 0:
        raise ValueError(f"output_dim must be positive, got {output_dim}.")
    mean = values.mean(axis=0)
    matrix = np.random.default_rng(seed).standard_normal((values.shape[1], output_dim))
    matrix /= np.sqrt(float(values.shape[1]))
    projected = (values - mean) @ matrix
    output_mean = projected.mean(axis=0)
    output_scale = projected.std(axis=0, ddof=0)
    output_scale[output_scale < 1e-12] = 1.0
    return LinearProjection(mean=mean, matrix=matrix, output_mean=output_mean, output_scale=output_scale)


def apply_linear_projection(values: np.ndarray, projection: LinearProjection) -> np.ndarray:
    values = _as_2d(values, "values")
    if values.shape[1] != projection.matrix.shape[0]:
        raise ValueError("Projection input dimension mismatch.")
    return ((values - projection.mean) @ projection.matrix - projection.output_mean) / projection.output_scale


def conditioned_shuffle_indices(
    condition_columns: Sequence[Sequence[Any]],
    *,
    seed: int = 0,
) -> np.ndarray:
    """Shuffle within exact condition strata while avoiding fixed points when possible."""
    if not condition_columns:
        raise ValueError("At least one shuffle condition is required.")
    row_count = len(condition_columns[0])
    if any(len(column) != row_count for column in condition_columns):
        raise ValueError("Shuffle condition columns must have equal lengths.")
    groups: dict[tuple[Any, ...], list[int]] = defaultdict(list)
    for index, key in enumerate(zip(*condition_columns)):
        groups[tuple(key)].append(index)
    rng = np.random.default_rng(seed)
    indices = np.arange(row_count)
    for group in groups.values():
        if len(group) < 2:
            continue
        ordered = np.asarray(group)[rng.permutation(len(group))]
        indices[ordered] = np.roll(ordered, 1)
    return indices


def build_incremental_predictors(
    *,
    c_train: np.ndarray,
    c_test: np.ndarray,
    f_train: np.ndarray,
    f_test: np.ndarray,
    train_shuffle_conditions: Sequence[Sequence[Any]],
    test_shuffle_conditions: Sequence[Sequence[Any]],
    d_probe: int = 128,
    seed: int = 0,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Build C/F/C+F/equal-dimension/shuffled controls with exact matched dimensions."""
    c_projection = fit_linear_projection(c_train, output_dim=d_probe, seed=seed + 11)
    f_projection = fit_linear_projection(f_train, output_dim=d_probe, seed=seed + 23)
    rp_projection = fit_linear_projection(c_train, output_dim=d_probe, seed=seed + 37)
    c_train_p = apply_linear_projection(c_train, c_projection)
    c_test_p = apply_linear_projection(c_test, c_projection)
    f_train_p = apply_linear_projection(f_train, f_projection)
    f_test_p = apply_linear_projection(f_test, f_projection)
    rp_train_p = apply_linear_projection(c_train, rp_projection)
    rp_test_p = apply_linear_projection(c_test, rp_projection)
    shuffled_train = f_train_p[
        conditioned_shuffle_indices(train_shuffle_conditions, seed=seed + 101)
    ]
    shuffled_test = f_test_p[
        conditioned_shuffle_indices(test_shuffle_conditions, seed=seed + 103)
    ]
    train = {
        "C": c_train_p,
        "Fsub": f_train_p,
        "C+Fsub": np.concatenate([c_train_p, f_train_p], axis=1),
        "C+RP(C)": np.concatenate([c_train_p, rp_train_p], axis=1),
        "C+shuffled-Fsub": np.concatenate([c_train_p, shuffled_train], axis=1),
    }
    test = {
        "C": c_test_p,
        "Fsub": f_test_p,
        "C+Fsub": np.concatenate([c_test_p, f_test_p], axis=1),
        "C+RP(C)": np.concatenate([c_test_p, rp_test_p], axis=1),
        "C+shuffled-Fsub": np.concatenate([c_test_p, shuffled_test], axis=1),
    }
    return train, test


def _fit_ridge(x: np.ndarray, y: np.ndarray, alpha: float) -> tuple[np.ndarray, np.ndarray]:
    x = _as_2d(x, "x")
    y = np.asarray(y, dtype=np.float64)
    if y.ndim == 1:
        y = y[:, None]
    if y.ndim != 2 or y.shape[0] != x.shape[0]:
        raise ValueError("x/y row counts must match and y must be [N,M].")
    x_mean = x.mean(axis=0)
    y_mean = y.mean(axis=0)
    centered_x = x - x_mean
    centered_y = y - y_mean
    regularizer = float(alpha) * np.eye(centered_x.shape[1], dtype=np.float64)
    coefficient = np.linalg.solve(centered_x.T @ centered_x + regularizer, centered_x.T @ centered_y)
    return coefficient, y_mean - x_mean @ coefficient


def r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    if y_true.ndim == 1:
        y_true = y_true[:, None]
    if y_pred.ndim == 1:
        y_pred = y_pred[:, None]
    if y_true.shape != y_pred.shape:
        raise ValueError(f"y_true/y_pred shapes differ: {y_true.shape} vs {y_pred.shape}.")
    numerator = np.sum(np.square(y_true - y_pred), axis=0)
    denominator = np.sum(np.square(y_true - y_true.mean(axis=0, keepdims=True)), axis=0)
    valid = denominator > _EPS
    if not np.any(valid):
        return float("nan")
    return float(1.0 - numerator[valid].sum() / denominator[valid].sum())


def incremental_r2(
    *,
    train: Mapping[str, np.ndarray],
    test: Mapping[str, np.ndarray],
    target_train: Optional[np.ndarray] = None,
    target_test: Optional[np.ndarray] = None,
    target: Optional[np.ndarray] = None,
    alpha: float = 1e-3,
) -> dict[str, float]:
    """Fit each frozen-feature predictor on train and evaluate once on test."""
    if set(train) != set(test):
        raise ValueError("Train/test predictor names must match.")
    if target_train is None or target_test is None:
        if target is None:
            raise ValueError("Provide explicit target_train/target_test arrays.")
        target = np.asarray(target, dtype=np.float64)
        train_rows = next(iter(train.values())).shape[0]
        target_train = target[:train_rows]
        target_test = target[train_rows:]
    if target_train is None or target_test is None:
        raise ValueError("Target arrays could not be resolved.")
    results: dict[str, float] = {}
    for name, x_train in train.items():
        coefficient, intercept = _fit_ridge(x_train, target_train, alpha)
        prediction = np.asarray(test[name], dtype=np.float64) @ coefficient + intercept
        results[name] = r2_score(target_test, prediction)
    if "C" in results and "C+Fsub" in results:
        results["delta_r2_Fsub_given_C"] = results["C+Fsub"] - results["C"]
    if "C+RP(C)" in results and "C+Fsub" in results:
        results["delta_r2_Fsub_given_matched_control"] = results["C+Fsub"] - results["C+RP(C)"]
    if "C+shuffled-Fsub" in results and "C+Fsub" in results:
        results["delta_r2_Fsub_given_shuffled"] = results["C+Fsub"] - results["C+shuffled-Fsub"]
    return results


def grouped_bootstrap_ci(
    values: Sequence[float],
    group_ids: Sequence[Any],
    *,
    confidence: float = 0.95,
    iterations: int = 2000,
    seed: int = 0,
) -> tuple[float, float]:
    """Bootstrap a mean by resampling base-state groups, never individual variants."""
    values_array = np.asarray(values, dtype=np.float64)
    if values_array.ndim != 1 or values_array.size != len(group_ids):
        raise ValueError("Bootstrap values and group_ids must be equal-length vectors.")
    groups = sorted(set(group_ids), key=str)
    if len(groups) < 2:
        raise ValueError("Grouped bootstrap requires at least two groups.")
    group_values = {group: values_array[np.asarray([item == group for item in group_ids])].mean() for group in groups}
    rng = np.random.default_rng(seed)
    estimates = np.empty(int(iterations), dtype=np.float64)
    for index in range(int(iterations)):
        sampled = rng.choice(groups, size=len(groups), replace=True)
        estimates[index] = np.mean([group_values[group] for group in sampled])
    tail = (1.0 - float(confidence)) / 2.0
    return float(np.quantile(estimates, tail)), float(np.quantile(estimates, 1.0 - tail))


def cca_correlations(left: np.ndarray, right: np.ndarray, *, rank: int = 16, ridge: float = 1e-6) -> np.ndarray:
    left = _as_2d(left, "left")
    right = _as_2d(right, "right")
    if left.shape[0] != right.shape[0]:
        raise ValueError("CCA operands must have equal row counts.")
    left = left - left.mean(axis=0, keepdims=True)
    right = right - right.mean(axis=0, keepdims=True)
    n = max(1, left.shape[0] - 1)
    sxx = left.T @ left / n + ridge * np.eye(left.shape[1])
    syy = right.T @ right / n + ridge * np.eye(right.shape[1])
    sxy = left.T @ right / n

    def inv_sqrt(matrix: np.ndarray) -> np.ndarray:
        eigenvalues, eigenvectors = np.linalg.eigh(matrix)
        return eigenvectors @ np.diag(1.0 / np.sqrt(np.maximum(eigenvalues, ridge))) @ eigenvectors.T

    values = np.linalg.svd(inv_sqrt(sxx) @ sxy @ inv_sqrt(syy), compute_uv=False)
    return values[: min(int(rank), values.size)]


def _rankdata(values: np.ndarray) -> np.ndarray:
    """Return zero-based average ranks so AUC handles tied scores exactly."""
    order = np.argsort(values, kind="mergesort")
    sorted_values = values[order]
    ranks = np.empty(values.size, dtype=np.float64)
    start = 0
    while start < values.size:
        stop = start + 1
        while stop < values.size and sorted_values[stop] == sorted_values[start]:
            stop += 1
        ranks[order[start:stop]] = (start + stop - 1) / 2.0
        start = stop
    return ranks


def pairwise_auc(scores: np.ndarray, labels: np.ndarray) -> float:
    scores = np.asarray(scores, dtype=np.float64).reshape(-1)
    labels = np.asarray(labels, dtype=bool).reshape(-1)
    if scores.size != labels.size or labels.sum() == 0 or labels.sum() == labels.size:
        raise ValueError("pairwise_auc requires both positive and negative examples.")
    positive_count = int(labels.sum())
    negative_count = int((~labels).sum())
    positive_ranks = _rankdata(scores)[labels]
    return float(
        (positive_ranks.sum() - positive_count * (positive_count - 1) / 2.0)
        / (positive_count * negative_count)
    )


def transition_retrieval_accuracy(
    embeddings: np.ndarray,
    *,
    base_ids: Sequence[Any],
    transition_ids: Sequence[Any],
    background_ids: Sequence[Any],
) -> float:
    """Retrieve the same transition from a different background within each base state."""
    embeddings = _as_2d(embeddings, "embeddings")
    if not (len(base_ids) == len(transition_ids) == len(background_ids) == embeddings.shape[0]):
        raise ValueError("Retrieval metadata arrays must match embedding rows.")
    correct = 0
    total = 0
    for query in range(embeddings.shape[0]):
        candidates = [
            index
            for index in range(embeddings.shape[0])
            if base_ids[index] == base_ids[query] and background_ids[index] != background_ids[query]
        ]
        if not candidates:
            continue
        distances = cosine_distance(embeddings[candidates], embeddings[query][None, :])
        nearest = candidates[int(np.argmin(distances))]
        total += 1
        correct += int(transition_ids[nearest] == transition_ids[query])
    return float(correct / total) if total else float("nan")


def retrieval_accuracy(
    embeddings: np.ndarray,
    query_ids: Sequence[Any],
    candidate_ids: Sequence[Any],
    group_ids: Sequence[Any],
) -> float:
    """Backward-compatible generic grouped retrieval diagnostic."""
    embeddings = _as_2d(embeddings, "embeddings")
    if not (len(query_ids) == len(candidate_ids) == len(group_ids) == embeddings.shape[0]):
        raise ValueError("Retrieval metadata arrays must match embedding rows.")
    correct = 0
    total = 0
    for group in sorted(set(group_ids), key=str):
        indices = [index for index, value in enumerate(group_ids) if value == group]
        if len(indices) < 2:
            continue
        for query in indices:
            candidates = [index for index in indices if index != query]
            nearest = candidates[int(np.argmin(cosine_distance(embeddings[candidates], embeddings[query])))]
            total += 1
            correct += int(query_ids[nearest] == query_ids[query] and candidate_ids[nearest] == candidate_ids[query])
    return float(correct / total) if total else float("nan")


def action_mediation(
    recipient: np.ndarray,
    donor_full: np.ndarray,
    swapped: np.ndarray,
    *,
    epsilon: float = 1e-12,
) -> dict[str, float]:
    recipient = np.asarray(recipient, dtype=np.float64).reshape(-1)
    donor_full = np.asarray(donor_full, dtype=np.float64).reshape(-1)
    swapped = np.asarray(swapped, dtype=np.float64).reshape(-1)
    if not (recipient.shape == donor_full.shape == swapped.shape):
        raise ValueError("Action vectors must have equal flattened shapes.")
    full_delta = donor_full - recipient
    swap_delta = swapped - recipient
    full_norm = float(np.linalg.norm(full_delta))
    swap_norm = float(np.linalg.norm(swap_delta))
    cosine = float(np.dot(swap_delta, full_delta) / max(swap_norm * full_norm, epsilon))
    mediation = float(np.dot(swap_delta, full_delta) / max(np.dot(full_delta, full_delta), epsilon))
    return {
        "fmc_cosine": cosine,
        "mediation_fraction": mediation,
        "full_delta_norm": full_norm,
        "swap_delta_norm": swap_norm,
    }


def action_sensitivity_ratio(
    transition_effects: Sequence[float],
    background_effects: Sequence[float],
    *,
    epsilon: float = 1e-12,
) -> float:
    transition = np.asarray(transition_effects, dtype=np.float64)
    background = np.asarray(background_effects, dtype=np.float64)
    if transition.size == 0 or background.size == 0:
        raise ValueError("RSR_action requires transition and background effects.")
    return float(np.median(transition) / max(float(np.median(background)), epsilon))


def select_candidate_cells(
    rows: Sequence[Mapping[str, Any]],
    *,
    max_candidates: int = 12,
    layer_bands: Sequence[tuple[int, int]] = ((0, 9), (10, 19), (20, 29)),
    candidate_paths: Sequence[str] = ("Fsub-deploy",),
) -> list[dict[str, Any]]:
    """Freeze candidates from validation metrics with K/V coverage in every layer band."""
    if max_candidates < 2 * len(layer_bands):
        raise ValueError("max_candidates is too small for one K and one V cell per layer band.")
    allowed_paths = {str(path) for path in candidate_paths}
    eligible = [
        dict(row)
        for row in rows
        if str(row.get("feature_type", "")).lower() in {"k", "v"}
        and str(row.get("path")) in allowed_paths
    ]

    def score(row: Mapping[str, Any]) -> tuple[float, float]:
        def finite(value: Any) -> float:
            value = float(value)
            return value if np.isfinite(value) else -np.inf

        if str(row.get("path")) == "Fsub-deploy":
            return finite(row.get("delta_r2_Fsub_given_C", -np.inf)), finite(row.get("raw_tnr", -np.inf))
        return finite(row.get("raw_tnr", -np.inf)), finite(row.get("residualized_probe", -np.inf))

    selected: list[dict[str, Any]] = []
    selected_keys: set[tuple[Any, ...]] = set()

    def add(row: dict[str, Any]) -> None:
        key = tuple(row.get(name) for name in ("path", "sigma", "layer", "feature_type", "token_group"))
        if key not in selected_keys:
            selected.append(row)
            selected_keys.add(key)

    for band_start, band_end in layer_bands:
        for feature_type in ("k", "v"):
            band_rows = [
                row
                for row in eligible
                if feature_type == str(row.get("feature_type", "")).lower()
                and band_start <= int(row.get("layer", -1)) <= band_end
            ]
            if not band_rows:
                raise ValueError(f"No eligible {feature_type.upper()} cell in layer band {band_start}-{band_end}.")
            add(max(band_rows, key=score))
    for row in sorted(eligible, key=score, reverse=True):
        if len(selected) >= max_candidates:
            break
        add(row)
    return selected[:max_candidates]


def classify_cell(
    *,
    oracle_transition: bool,
    incremental_prior: bool,
    raw_background_stable: bool,
    residualized_transition: bool,
    action_relevant: bool,
) -> str:
    if incremental_prior and raw_background_stable and action_relevant:
        return "deployed-incremental-action-relevant-prior"
    if raw_background_stable and oracle_transition:
        return "native-background-stable-transition"
    if residualized_transition and not raw_background_stable:
        return "mixed-but-linearly-extractable"
    if oracle_transition and not incremental_prior:
        return "oracle-only-transition"
    if oracle_transition:
        return "current-redundant-transition"
    return "no-transition-evidence"


def estimate_storage_bytes(
    *,
    samples: int,
    layers: int,
    tokens: int,
    hidden_dim: int,
    feature_types: int = 3,
    bytes_per_value: int = 2,
    paths: int = 3,
    sigmas: int = 5,
) -> int:
    values = int(samples) * int(layers) * int(tokens) * int(hidden_dim)
    return values * int(feature_types) * int(bytes_per_value) * int(paths) * int(sigmas)


def enforce_storage_budget(estimated_bytes: int, *, budget_gib: float = 200.0) -> dict[str, float]:
    estimated_bytes = int(estimated_bytes)
    budget_bytes = int(float(budget_gib) * (1024**3))
    if estimated_bytes > budget_bytes:
        raise RuntimeError(
            f"Estimated feature storage {estimated_bytes / (1024**3):.2f} GiB exceeds "
            f"the hard budget of {float(budget_gib):.2f} GiB."
        )
    return {
        "estimated_bytes": float(estimated_bytes),
        "estimated_gib": estimated_bytes / (1024**3),
        "budget_gib": float(budget_gib),
        "remaining_gib": (budget_bytes - estimated_bytes) / (1024**3),
    }


def enforce_stage_budgets(
    *,
    stage_a_bytes: int,
    stage_b_bytes: int,
    stage_a_gib: float = 25.0,
    stage_b_gib: float = 175.0,
    total_gib: float = 200.0,
) -> dict[str, dict[str, float]]:
    return {
        "stage_a": enforce_storage_budget(stage_a_bytes, budget_gib=stage_a_gib),
        "stage_b": enforce_storage_budget(stage_b_bytes, budget_gib=stage_b_gib),
        "total": enforce_storage_budget(stage_a_bytes + stage_b_bytes, budget_gib=total_gib),
    }
