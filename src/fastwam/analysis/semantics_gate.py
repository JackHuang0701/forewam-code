"""Fail-fast G0 checks for deployment/oracle semantics and current leakage."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from .transition_geometry import _fit_ridge, r2_score
from .video_slots import SLOT_GROUPS, SLOT_ORDERS


FeatureTree = Mapping[str, Any]


def _array(value: Any) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    result = np.asarray(value)
    if result.dtype == object:
        raise ValueError("Feature values must be numeric arrays.")
    return result


def compare_feature_trees(
    left: FeatureTree,
    right: FeatureTree,
    *,
    atol: float = 0.0,
    rtol: float = 0.0,
) -> dict[str, Any]:
    if set(left) != set(right):
        return {
            "passed": False,
            "reason": "feature keys differ",
            "left_only": sorted(set(left) - set(right)),
            "right_only": sorted(set(right) - set(left)),
        }
    max_abs = 0.0
    failures: list[str] = []
    bitwise_failures: list[str] = []
    for key in sorted(left):
        left_array = _array(left[key])
        right_array = _array(right[key])
        if left_array.shape != right_array.shape:
            failures.append(f"{key}: shape {left_array.shape} != {right_array.shape}")
            continue
        if left_array.size:
            max_abs = max(max_abs, float(np.max(np.abs(left_array.astype(np.float64) - right_array))))
        if not np.array_equal(left_array, right_array, equal_nan=False):
            bitwise_failures.append(key)
        if not np.allclose(left_array, right_array, atol=atol, rtol=rtol, equal_nan=False):
            failures.append(key)
    return {
        "passed": not failures,
        "bitwise_passed": not bitwise_failures,
        "bitwise_failed_features": bitwise_failures,
        "max_abs_difference": max_abs,
        "failed_features": failures,
        "atol": float(atol),
        "rtol": float(rtol),
    }


def c_to_f_duplication_diagnostics(
    *,
    c_train: np.ndarray,
    f_train: np.ndarray,
    c_test: np.ndarray,
    f_test: np.ndarray,
    alpha: float = 1e-3,
) -> dict[str, float]:
    """Measure pooled C/F similarity and how much F is linearly predictable from C."""
    arrays = [np.asarray(value, dtype=np.float64) for value in (c_train, f_train, c_test, f_test)]
    if any(value.ndim != 2 for value in arrays):
        raise ValueError("C/F duplication inputs must all be [N,D].")
    c_train, f_train, c_test, f_test = arrays
    if c_train.shape[0] != f_train.shape[0] or c_test.shape[0] != f_test.shape[0]:
        raise ValueError("C/F train and test row counts must match.")
    coefficient, intercept = _fit_ridge(c_train, f_train, alpha)
    prediction = c_test @ coefficient + intercept
    residual = f_test - prediction
    result = {
        "c_to_f_r2": r2_score(f_test, prediction),
        "residual_energy_ratio": float(
            np.sum(np.square(residual)) / max(float(np.sum(np.square(f_test))), np.finfo(np.float64).eps)
        ),
    }
    if c_test.shape[1] == f_test.shape[1]:
        numerator = np.sum(c_test * f_test, axis=1)
        denominator = np.linalg.norm(c_test, axis=1) * np.linalg.norm(f_test, axis=1)
        result["median_c_f_cosine"] = float(
            np.median(numerator / np.maximum(denominator, np.finfo(np.float64).eps))
        )
    else:
        result["median_c_f_cosine"] = float("nan")
    return result


def evaluate_semantics_gate(
    *,
    deployed_with_future_a: FeatureTree,
    deployed_with_future_b: FeatureTree,
    substrate_sigma_one: FeatureTree,
    oracle_sigma_one: FeatureTree,
    current_by_future: Sequence[FeatureTree],
    deployed_by_seed: Mapping[Any, FeatureTree],
    register_layout: Mapping[str, Any],
    expect_empty_d: bool = True,
    atol: float = 0.0,
    rtol: float = 0.0,
    fail_fast: bool = True,
) -> dict[str, Any]:
    """Evaluate the no-future-leak, sigma equivalence, current isolation, and seed checks."""
    tests: dict[str, dict[str, Any]] = {}
    tests["gt_future_replacement_invariant"] = compare_feature_trees(
        deployed_with_future_a, deployed_with_future_b, atol=atol, rtol=rtol
    )
    tests["sigma_one_oracle_substrate_equivalent"] = compare_feature_trees(
        substrate_sigma_one, oracle_sigma_one, atol=atol, rtol=rtol
    )
    if len(current_by_future) < 2:
        raise ValueError("Current-leak check requires at least two GT-future variants.")
    if any(not _is_current_slot_key(key) for tree in current_by_future for key in tree):
        raise ValueError("current_by_future must contain C-slot features only; pass F/R/D separately.")
    current_comparisons = [
        compare_feature_trees(current_by_future[0], candidate, atol=atol, rtol=rtol)
        for candidate in current_by_future[1:]
    ]
    tests["current_slots_future_invariant"] = {
        "passed": all(item["passed"] for item in current_comparisons),
        "comparisons": current_comparisons,
    }
    if len(deployed_by_seed) < 2:
        raise ValueError("Seed/cache-reuse check requires at least two substrate seeds.")
    seed_items = list(deployed_by_seed.items())
    seed_comparisons = [
        {
            "seed": str(seed),
            **compare_feature_trees(seed_items[0][1], tree, atol=atol, rtol=rtol),
        }
        for seed, tree in seed_items[1:]
    ]
    tests["seed_changes_substrate"] = {
        "passed": any(not item["passed"] for item in seed_comparisons),
        "reference_seed": str(seed_items[0][0]),
        "comparisons": seed_comparisons,
    }
    length_keys = {f"{name.lower()}_len" for name in SLOT_GROUPS}
    layout = {}
    layout_errors: list[str] = []
    metadata_keys = {"slot_order", "original_video_seq_len", "augmented_video_seq_len"}
    unexpected_keys = set(register_layout) - length_keys - metadata_keys
    if unexpected_keys:
        layout_errors.append(f"unexpected keys: {sorted(unexpected_keys)}")
    for key in sorted(length_keys):
        if key not in register_layout:
            layout_errors.append(f"missing {key}")
            continue
        try:
            layout[key] = int(register_layout[key])
        except (TypeError, ValueError):
            layout_errors.append(f"{key} is not an integer")
    slot_order = register_layout.get("slot_order", "CRDF")
    if not isinstance(slot_order, str) or slot_order not in SLOT_ORDERS:
        layout_errors.append(f"invalid slot_order={slot_order!r}")
    elif "slot_order" in register_layout:
        layout["slot_order"] = slot_order
    lengths_complete = not (length_keys - set(layout))
    tests["layout_recorded"] = {
        "passed": not layout_errors
        and lengths_complete
        and all(layout[key] >= 0 for key in length_keys)
        and (not expect_empty_d or layout.get("d_len") == 0),
        "layout": layout,
        "d_is_empty": layout.get("d_len") == 0,
    }
    if layout_errors:
        tests["layout_recorded"]["errors"] = layout_errors
    passed = all(test["passed"] for test in tests.values())
    result = {"status": "passed" if passed else "failed", "tests": tests}
    if fail_fast and not passed:
        failed = [name for name, test in tests.items() if not test["passed"]]
        raise RuntimeError(f"WAN2.1 semantics gate failed: {failed}.")
    return result


def _is_current_slot_key(key: Any) -> bool:
    normalized = str(key).upper().replace("\\", "/")
    return normalized == "C" or normalized.endswith("/C") or normalized.endswith("_C")
