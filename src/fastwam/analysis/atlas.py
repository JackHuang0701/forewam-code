"""Stage A atlas computations for collected, frozen WAN2.1 features."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from .transition_geometry import (
    _fit_ridge,
    action_mediation,
    build_incremental_predictors,
    cca_correlations,
    contrast_matrix,
    contrast_pairs,
    covariance_decomposition,
    cosine_distance,
    effective_rank,
    incremental_r2,
    orthonormal_basis,
    pairwise_auc,
    participation_ratio,
    principal_angle_overlap,
    projection_ratio,
    randomized_svd,
    r2_score,
    residualize,
    tnr,
    transition_retrieval_accuracy,
)


def _column(rows: Sequence[Mapping[str, Any]], name: str) -> np.ndarray:
    try:
        return np.asarray([row[name] for row in rows])
    except KeyError as error:
        raise ValueError(f"Atlas metadata is missing required column {name!r}.") from error


def _descriptor_matrix(rows: Sequence[Mapping[str, Any]]) -> np.ndarray:
    try:
        result = np.stack([np.asarray(row["transition_descriptor"], dtype=np.float64) for row in rows])
    except KeyError as error:
        raise ValueError("Atlas rows require a transition_descriptor vector.") from error
    if result.ndim != 2:
        raise ValueError(f"transition_descriptor matrix must be 2D, got {result.shape}.")
    return result


def fit_matched_bases(
    values: np.ndarray,
    rows: Sequence[Mapping[str, Any]],
    *,
    transition_rank: int = 16,
    background_rank: int = 16,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    base_ids = _column(rows, "base_state_id")
    transition_ids = _column(rows, "transition_id")
    background_ids = _column(rows, "background_id")
    transition_pairs, background_pairs = contrast_pairs(
        base_ids=base_ids,
        transition_ids=transition_ids,
        background_ids=background_ids,
    )
    transition_basis = orthonormal_basis(
        contrast_matrix(values, transition_pairs),
        rank=min(int(transition_rank), len(transition_pairs), values.shape[1]),
        seed=seed,
    )
    background_basis = orthonormal_basis(
        contrast_matrix(values, background_pairs),
        rank=min(int(background_rank), len(background_pairs), values.shape[1]),
        seed=seed + 1,
    )
    return transition_basis, background_basis


def analyze_oracle_cell(
    *,
    train_values: np.ndarray,
    train_rows: Sequence[Mapping[str, Any]],
    eval_values: np.ndarray,
    eval_rows: Sequence[Mapping[str, Any]],
    svd_rank: int = 128,
    subspace_rank: int = 16,
    ridge_alpha: float = 1e-3,
    permutation_iterations: int = 200,
    seed: int = 0,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Analyze one oracle cell with train-fitted bases and a held-out evaluation split."""
    train_values = np.asarray(train_values, dtype=np.float64)
    eval_values = np.asarray(eval_values, dtype=np.float64)
    if train_values.ndim != 2 or eval_values.ndim != 2 or train_values.shape[1] != eval_values.shape[1]:
        raise ValueError("Oracle train/eval features must be 2D with the same feature dimension.")
    transition_basis, background_basis = fit_matched_bases(
        train_values,
        train_rows,
        transition_rank=subspace_rank,
        background_rank=subspace_rank,
        seed=seed,
    )
    train_residual = residualize(train_values, background_basis)
    raw = tnr(
        eval_values,
        base_ids=_column(eval_rows, "base_state_id"),
        transition_ids=_column(eval_rows, "transition_id"),
        background_ids=_column(eval_rows, "background_id"),
    )
    eval_residual = residualize(eval_values, background_basis)
    residualized = tnr(
        eval_residual,
        base_ids=_column(eval_rows, "base_state_id"),
        transition_ids=_column(eval_rows, "transition_id"),
        background_ids=_column(eval_rows, "background_id"),
    )
    svd = randomized_svd(train_values, rank=min(svd_rank, *train_values.shape), seed=seed)
    residual_svd = randomized_svd(train_residual, rank=min(svd_rank, *train_residual.shape), seed=seed + 29)
    descriptor_train = _descriptor_matrix(train_rows)
    descriptor_eval = _descriptor_matrix(eval_rows)
    coefficient, intercept = _fit_ridge(train_values, descriptor_train, ridge_alpha)
    descriptor_prediction = eval_values @ coefficient + intercept
    descriptor_r2 = r2_score(descriptor_eval, descriptor_prediction)
    background_probe = _classification_probe(
        train_values,
        _column(train_rows, "background_id"),
        eval_values,
        _column(eval_rows, "background_id"),
        alpha=ridge_alpha,
        permutation_iterations=permutation_iterations,
        seed=seed,
    )
    transition_pairs, background_pairs = contrast_pairs(
        base_ids=_column(eval_rows, "base_state_id"),
        transition_ids=_column(eval_rows, "transition_id"),
        background_ids=_column(eval_rows, "background_id"),
    )
    pair_scores = np.concatenate(
        [
            _pair_distances(eval_values, transition_pairs),
            _pair_distances(eval_values, background_pairs),
        ]
    )
    pair_labels = np.concatenate(
        [np.ones(len(transition_pairs), dtype=bool), np.zeros(len(background_pairs), dtype=bool)]
    )
    pair_auc = pairwise_auc(pair_scores, pair_labels)
    overlap = _task_subspace_overlap(train_values, train_rows, rank=subspace_rank, seed=seed)
    result = {
        "k90": effective_rank(svd, 0.90),
        "k95": effective_rank(svd, 0.95),
        "captured_variance": float(svd.explained_variance_ratio.sum()),
        "participation_ratio": participation_ratio(train_values),
        "raw_tnr": raw["tnr"],
        "raw_transition_distance": raw["transition_median"],
        "raw_background_distance": raw["background_median"],
        "residualized_tnr": residualized["tnr"],
        "delta_tnr": residualized["tnr"] - raw["tnr"],
        "transition_descriptor_r2": descriptor_r2,
        "cca_mean": float(np.mean(cca_correlations(eval_values, descriptor_eval, rank=subspace_rank))),
        "pairwise_transition_auc": pair_auc,
        "transition_retrieval_accuracy": transition_retrieval_accuracy(
            eval_values,
            base_ids=_column(eval_rows, "base_state_id"),
            transition_ids=_column(eval_rows, "transition_id"),
            background_ids=_column(eval_rows, "background_id"),
        ),
        "task_principal_angle_overlap": overlap,
        **{f"background_{key}": value for key, value in background_probe.items()},
    }
    arrays = {
        "svd_mean": svd.mean,
        "svd_components": svd.components,
        "svd_singular_values": svd.singular_values,
        "svd_explained_variance_ratio": svd.explained_variance_ratio,
        "residualized_svd_mean": residual_svd.mean,
        "residualized_svd_components": residual_svd.components,
        "residualized_svd_singular_values": residual_svd.singular_values,
        "residualized_svd_explained_variance_ratio": residual_svd.explained_variance_ratio,
        "transition_basis": transition_basis,
        "background_basis": background_basis,
    }
    return result, arrays


def analyze_generic_cell(
    *,
    train_values: np.ndarray,
    train_rows: Sequence[Mapping[str, Any]],
    eval_values: np.ndarray,
    eval_rows: Sequence[Mapping[str, Any]],
    svd_rank: int = 128,
    ridge_alpha: float = 1e-3,
    permutation_iterations: int = 200,
    seed: int = 0,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Compute rank and background accessibility without a realized-transition claim."""
    svd = randomized_svd(train_values, rank=min(svd_rank, *train_values.shape), seed=seed)
    background_probe = _classification_probe(
        train_values,
        _column(train_rows, "background_id"),
        eval_values,
        _column(eval_rows, "background_id"),
        alpha=ridge_alpha,
        permutation_iterations=permutation_iterations,
        seed=seed,
    )
    result = {
        "k90": effective_rank(svd, 0.90),
        "k95": effective_rank(svd, 0.95),
        "captured_variance": float(svd.explained_variance_ratio.sum()),
        "participation_ratio": participation_ratio(train_values),
        **{f"background_{key}": value for key, value in background_probe.items()},
    }
    arrays = {
        "svd_mean": svd.mean,
        "svd_components": svd.components,
        "svd_singular_values": svd.singular_values,
        "svd_explained_variance_ratio": svd.explained_variance_ratio,
    }
    return result, arrays


def _pair_distances(values: np.ndarray, pairs: Sequence[tuple[int, int]]) -> np.ndarray:
    return np.asarray([float(cosine_distance(values[left], values[right])) for left, right in pairs], dtype=np.float64)


def _classification_probe(
    train_values: np.ndarray,
    train_labels: np.ndarray,
    eval_values: np.ndarray,
    eval_labels: np.ndarray,
    *,
    alpha: float,
    permutation_iterations: int,
    seed: int,
) -> dict[str, float]:
    classes = sorted(set(train_labels), key=str)
    if any(label not in classes for label in eval_labels):
        return {"balanced_accuracy": float("nan"), "normalized_excess_accuracy": float("nan"), "p_value": float("nan")}
    targets = np.stack([[float(label == item) for item in classes] for label in train_labels])
    coefficient, intercept = _fit_ridge(train_values, targets, alpha)
    predictions = np.asarray(classes, dtype=object)[np.argmax(eval_values @ coefficient + intercept, axis=1)]
    accuracy = _balanced_accuracy(eval_labels, predictions, classes)
    chance = 1.0 / len(classes)
    rng = np.random.default_rng(seed)
    null_scores = np.empty(int(permutation_iterations), dtype=np.float64)
    for index in range(int(permutation_iterations)):
        shuffled = targets[rng.permutation(targets.shape[0])]
        null_coefficient, null_intercept = _fit_ridge(train_values, shuffled, alpha)
        null_predictions = np.asarray(classes, dtype=object)[
            np.argmax(eval_values @ null_coefficient + null_intercept, axis=1)
        ]
        null_scores[index] = _balanced_accuracy(eval_labels, null_predictions, classes)
    return {
        "balanced_accuracy": accuracy,
        "normalized_excess_accuracy": (accuracy - chance) / max(1.0 - chance, np.finfo(np.float64).eps),
        "p_value": float((1 + np.sum(null_scores >= accuracy)) / (1 + len(null_scores))),
    }


def _balanced_accuracy(labels: np.ndarray, predictions: np.ndarray, classes: Sequence[Any]) -> float:
    recalls = []
    for item in classes:
        mask = labels == item
        if np.any(mask):
            recalls.append(float(np.mean(predictions[mask] == item)))
    return float(np.mean(recalls)) if recalls else float("nan")


def _task_subspace_overlap(
    values: np.ndarray,
    rows: Sequence[Mapping[str, Any]],
    *,
    rank: int,
    seed: int,
) -> float:
    task_ids = _column(rows, "task_id")
    bases: list[np.ndarray] = []
    for task in sorted(set(task_ids), key=str):
        indices = np.flatnonzero(task_ids == task)
        task_rows = [rows[int(index)] for index in indices]
        task_pairs, _ = contrast_pairs(
            base_ids=_column(task_rows, "base_state_id"),
            transition_ids=_column(task_rows, "transition_id"),
            background_ids=_column(task_rows, "background_id"),
        )
        if not task_pairs:
            continue
        task_contrasts = contrast_matrix(values[indices], task_pairs)
        bases.append(
            orthonormal_basis(
                task_contrasts,
                rank=min(rank, len(task_pairs), values.shape[1]),
                seed=seed + len(bases),
            )
        )
    overlaps = [
        principal_angle_overlap(bases[left], bases[right])
        for left in range(len(bases))
        for right in range(left + 1, len(bases))
    ]
    return float(np.mean(overlaps)) if overlaps else float("nan")


def analyze_substrate_variance(
    *,
    values: np.ndarray,
    rows: Sequence[Mapping[str, Any]],
    transition_basis: np.ndarray,
    background_basis: np.ndarray,
) -> dict[str, Any]:
    covariances = covariance_decomposition(
        values,
        state_ids=_column(rows, "base_state_id"),
        background_ids=_column(rows, "background_id"),
        seed_ids=_column(rows, "seed"),
    )
    result: dict[str, Any] = {}
    for name, covariance in covariances.items():
        result[name] = {
            "trace": float(np.trace(covariance)),
            **projection_ratio(covariance, transition_basis, background_basis),
        }
    covariance_bases = {
        name: _covariance_basis(covariance, rank=min(transition_basis.shape[1], covariance.shape[0]))
        for name, covariance in covariances.items()
    }
    result["principal_angle_overlap"] = {
        "state_seed": principal_angle_overlap(covariance_bases["state"], covariance_bases["seed"]),
        "state_background": principal_angle_overlap(covariance_bases["state"], covariance_bases["background"]),
        "seed_background": principal_angle_overlap(covariance_bases["seed"], covariance_bases["background"]),
    }
    return result


def _covariance_basis(covariance: np.ndarray, *, rank: int) -> np.ndarray:
    values, vectors = np.linalg.eigh(np.asarray(covariance, dtype=np.float64))
    order = np.argsort(values)[::-1][: max(1, int(rank))]
    return vectors[:, order]


def analyze_incremental_probe(
    *,
    c_train: np.ndarray,
    f_train: np.ndarray,
    target_train: np.ndarray,
    train_rows: Sequence[Mapping[str, Any]],
    c_eval: np.ndarray,
    f_eval: np.ndarray,
    target_eval: np.ndarray,
    eval_rows: Sequence[Mapping[str, Any]],
    d_probe: int = 128,
    alpha: float = 1e-3,
    bootstrap_iterations: int = 1000,
    seed: int = 0,
) -> dict[str, Any]:
    train_conditions = [
        _column(train_rows, "task_id"),
        _column(train_rows, "background_id"),
        _column(train_rows, "seed"),
    ]
    eval_conditions = [
        _column(eval_rows, "task_id"),
        _column(eval_rows, "background_id"),
        _column(eval_rows, "seed"),
    ]
    train, evaluation = build_incremental_predictors(
        c_train=c_train,
        c_test=c_eval,
        f_train=f_train,
        f_test=f_eval,
        train_shuffle_conditions=train_conditions,
        test_shuffle_conditions=eval_conditions,
        d_probe=d_probe,
        seed=seed,
    )
    result = incremental_r2(
        train=train,
        test=evaluation,
        target_train=target_train,
        target_test=target_eval,
        alpha=alpha,
    )
    predictions = {}
    for name, train_values in train.items():
        coefficient, intercept = _fit_ridge(train_values, target_train, alpha)
        predictions[name] = evaluation[name] @ coefficient + intercept
    lower, upper = _bootstrap_delta_r2(
        target=np.asarray(target_eval, dtype=np.float64),
        c_prediction=predictions["C"],
        cf_prediction=predictions["C+Fsub"],
        base_ids=_column(eval_rows, "base_state_id"),
        iterations=bootstrap_iterations,
        seed=seed,
    )
    result["delta_r2_ci95"] = [lower, upper]
    result["delta_r2_matched_control_ci95"] = list(
        _bootstrap_prediction_difference(
            target=np.asarray(target_eval, dtype=np.float64),
            better_prediction=predictions["C+Fsub"],
            baseline_prediction=predictions["C+RP(C)"],
            base_ids=_column(eval_rows, "base_state_id"),
            iterations=bootstrap_iterations,
            seed=seed + 1,
        )
    )
    result["delta_r2_shuffled_ci95"] = list(
        _bootstrap_prediction_difference(
            target=np.asarray(target_eval, dtype=np.float64),
            better_prediction=predictions["C+Fsub"],
            baseline_prediction=predictions["C+shuffled-Fsub"],
            base_ids=_column(eval_rows, "base_state_id"),
            iterations=bootstrap_iterations,
            seed=seed + 2,
        )
    )
    result["input_dimensions"] = {name: int(values.shape[1]) for name, values in train.items()}
    result["matched_control_dimension_ok"] = (
        train["C+Fsub"].shape[1] == train["C+RP(C)"].shape[1]
    )
    return result


def _bootstrap_delta_r2(
    *,
    target: np.ndarray,
    c_prediction: np.ndarray,
    cf_prediction: np.ndarray,
    base_ids: Sequence[Any],
    iterations: int,
    seed: int,
) -> tuple[float, float]:
    groups = sorted(set(base_ids), key=str)
    if len(groups) < 2:
        return float("nan"), float("nan")
    group_indices = {group: np.flatnonzero(np.asarray(base_ids) == group) for group in groups}
    rng = np.random.default_rng(seed)
    values = np.empty(int(iterations), dtype=np.float64)
    for index in range(int(iterations)):
        sampled = rng.choice(groups, size=len(groups), replace=True)
        row_indices = np.concatenate([group_indices[group] for group in sampled])
        values[index] = r2_score(target[row_indices], cf_prediction[row_indices]) - r2_score(
            target[row_indices], c_prediction[row_indices]
        )
    return float(np.quantile(values, 0.025)), float(np.quantile(values, 0.975))


def _bootstrap_prediction_difference(
    *,
    target: np.ndarray,
    better_prediction: np.ndarray,
    baseline_prediction: np.ndarray,
    base_ids: Sequence[Any],
    iterations: int,
    seed: int,
) -> tuple[float, float]:
    groups = sorted(set(base_ids), key=str)
    if len(groups) < 2:
        return float("nan"), float("nan")
    group_indices = {group: np.flatnonzero(np.asarray(base_ids) == group) for group in groups}
    rng = np.random.default_rng(seed)
    values = np.empty(int(iterations), dtype=np.float64)
    for index in range(int(iterations)):
        sampled = rng.choice(groups, size=len(groups), replace=True)
        row_indices = np.concatenate([group_indices[group] for group in sampled])
        values[index] = r2_score(target[row_indices], better_prediction[row_indices]) - r2_score(
            target[row_indices], baseline_prediction[row_indices]
        )
    return float(np.quantile(values, 0.025)), float(np.quantile(values, 0.975))


def aggregate_interventions(records: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Compute FMC/MF from action vectors while preserving intervention labels."""
    results = []
    for record in records:
        validate_intervention_record(record)
        metrics = action_mediation(
            np.asarray(record["recipient_action"]),
            np.asarray(record["donor_full_action"]),
            np.asarray(record["swap_action"]),
        )
        results.append({**dict(record), **metrics})
    return results


def summarize_interventions(records: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Summarize transition/background action effects without inventing a success claim."""
    grouped: dict[tuple[Any, ...], dict[str, list[float]]] = {}
    transition_names = {"oracle_different_transition_background_swap"}
    background_names = {
        "oracle_same_transition_background_swap",
        "deployed_background_swap",
        "deployed_seed_swap",
    }
    for record in records:
        key = (record.get("path"), record.get("layer"), str(record.get("feature_type")).lower())
        bucket = grouped.setdefault(key, {"transition": [], "background": []})
        name = str(record.get("intervention"))
        if name in transition_names:
            bucket["transition"].append(float(record["swap_delta_norm"]))
        elif name in background_names:
            bucket["background"].append(float(record["swap_delta_norm"]))
    results = []
    for key, bucket in sorted(grouped.items(), key=str):
        row = {"path": key[0], "layer": key[1], "feature_type": key[2], "transition_count": len(bucket["transition"]), "background_count": len(bucket["background"])}
        if bucket["transition"] and bucket["background"]:
            row["rsr_action"] = float(
                np.median(bucket["transition"]) / max(np.median(bucket["background"]), np.finfo(np.float64).eps)
            )
        else:
            row["rsr_action"] = float("nan")
        results.append(row)
    return results


def validate_intervention_record(record: Mapping[str, Any]) -> None:
    required = {
        "recipient_action",
        "donor_full_action",
        "swap_action",
        "feature_type",
        "layer",
        "seed",
        "donor_seed",
        "recipient_seed",
        "non_target_layer_unchanged",
        "c_slots_unchanged",
        "action_input_unchanged",
    }
    missing = sorted(required - set(record))
    if missing:
        raise ValueError(f"Intervention record is missing {missing}.")
    feature_type = str(record["feature_type"]).lower().replace("+", "")
    if feature_type not in {"k", "v", "kv"}:
        raise ValueError("Stage B action intervention may target K, V, or K+V only; hidden is geometry-only.")
    allowed_interventions = {
        "oracle_same_transition_background_swap",
        "oracle_different_transition_background_swap",
        "clean_restore",
        "attacked_replay",
        "deployed_background_swap",
        "deployed_seed_swap",
        "norm_matched_random",
        "zero_mask",
    }
    if str(record.get("intervention", "")) not in allowed_interventions:
        raise ValueError(f"Unknown or unregistered intervention {record.get('intervention')!r}.")
    if int(record["seed"]) < 0:
        raise ValueError("Intervention seed must be non-negative.")
    if "donor_seed" in record and "recipient_seed" in record and record["donor_seed"] != record["recipient_seed"]:
        raise ValueError("Donor and recipient must use the same action denoising seed.")
    for name in ("non_target_layer_unchanged", "c_slots_unchanged", "action_input_unchanged"):
        if name in record and not _record_bool(record[name]):
            raise ValueError(f"Intervention contract failed: {name}.")
    if "action_distribution_in_range" not in record or not _record_bool(record["action_distribution_in_range"]):
        raise ValueError("Intervention record must certify the empirical action-distribution bounds.")
    bounds = {"action_percentile_min", "action_percentile_max", "chunk_mahalanobis", "chunk_mahalanobis_p95"}
    missing_bounds = sorted(bounds - set(record))
    if missing_bounds:
        raise ValueError(f"Intervention record is missing distribution audit fields {missing_bounds}.")
    if float(record["action_percentile_min"]) < 1.0 or float(record["action_percentile_max"]) > 99.0:
        raise ValueError("Action intervention exceeds the pre-registered 1st-99th percentile bounds.")
    if float(record["chunk_mahalanobis"]) > float(record["chunk_mahalanobis_p95"]):
        raise ValueError("Action chunk exceeds the pre-registered 95th-percentile Mahalanobis bound.")


def _record_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, np.integer)):
        return bool(value)
    if isinstance(value, str):
        return value.strip().lower() in {"true", "1", "yes"}
    return False


def incremental_prior_gate(
    metrics: Mapping[str, Any],
    *,
    minimum_delta_r2: float = 0.02,
) -> dict[str, Any]:
    """Apply the pre-registered deployed-prior gate without changing model weights."""
    delta = float(metrics.get("delta_r2_Fsub_given_C", float("nan")))
    ci = metrics.get("delta_r2_ci95", (float("nan"), float("nan")))
    lower = float(ci[0]) if len(ci) >= 1 else float("nan")
    matched = float(metrics.get("delta_r2_Fsub_given_matched_control", float("nan")))
    shuffled = float(metrics.get("delta_r2_Fsub_given_shuffled", float("nan")))
    matched_ci = metrics.get("delta_r2_matched_control_ci95", (float("nan"), float("nan")))
    shuffled_ci = metrics.get("delta_r2_shuffled_ci95", (float("nan"), float("nan")))
    stability = metrics.get("stability", {})
    fold_deltas = [
        float(value["delta_r2_Fsub_given_C"])
        for value in stability.values()
        if isinstance(value, Mapping) and "delta_r2_Fsub_given_C" in value
    ]
    stability_complete = bool(stability) and len(fold_deltas) == len(stability)
    checks = {
        "ci_lower_positive": bool(np.isfinite(lower) and lower > 0.0),
        "minimum_effect": bool(np.isfinite(delta) and delta >= float(minimum_delta_r2)),
        "matched_control_positive": bool(
            np.isfinite(matched) and matched > 0.0 and np.isfinite(float(matched_ci[0])) and float(matched_ci[0]) > 0.0
        ),
        "shuffled_control_positive": bool(
            np.isfinite(shuffled) and shuffled > 0.0 and np.isfinite(float(shuffled_ci[0])) and float(shuffled_ci[0]) > 0.0
        ),
        "heldout_fold_positive": stability_complete and all(value > 0.0 for value in fold_deltas),
    }
    return {"passed": all(checks.values()), "checks": checks, "delta_r2": delta, "ci95": [lower, float(ci[1])]}
