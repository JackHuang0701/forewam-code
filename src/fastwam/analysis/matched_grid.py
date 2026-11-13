"""Schema and fail-fast checks for the matched transition/background corpus."""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np


TRANSITION_DESCRIPTOR_FIELDS = (
    "delta_obj_position_x",
    "delta_obj_position_y",
    "delta_obj_position_z",
    "delta_obj_rotation_x",
    "delta_obj_rotation_y",
    "delta_obj_rotation_z",
    "delta_ee_position_x",
    "delta_ee_position_y",
    "delta_ee_position_z",
    "delta_ee_rotation_x",
    "delta_ee_rotation_y",
    "delta_ee_rotation_z",
    "contact_on",
    "contact_off",
    "gripper_event",
    "target_motion",
)
CONTINUOUS_DESCRIPTOR_DIM = 12
REQUIRED_COLUMNS = (
    "sample_id",
    "task_id",
    "base_state_id",
    "transition_id",
    "background_id",
    "seed",
    "split",
)
RERENDER_INVARIANTS = (
    "state_delta_digest",
    "object_pose_trajectory_digest",
    "contact_trace_digest",
    "gripper_event_digest",
)


@dataclass(frozen=True)
class DescriptorStandardizer:
    mean: np.ndarray
    scale: np.ndarray


def stable_digest(value: Any) -> str:
    """Create a stable audit digest for simulator traces or numeric arrays."""
    if isinstance(value, np.ndarray):
        payload = {
            "dtype": str(value.dtype),
            "shape": list(value.shape),
            "data": np.asarray(value).tolist(),
        }
    else:
        payload = value
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def transition_descriptor(row: Mapping[str, Any]) -> np.ndarray:
    if "transition_descriptor" in row:
        descriptor = np.asarray(row["transition_descriptor"], dtype=np.float64).reshape(-1)
    else:
        missing = [field for field in TRANSITION_DESCRIPTOR_FIELDS if field not in row]
        if missing:
            raise ValueError(f"Transition descriptor is missing fields: {missing}.")
        descriptor = np.asarray([row[field] for field in TRANSITION_DESCRIPTOR_FIELDS], dtype=np.float64)
    if descriptor.shape != (len(TRANSITION_DESCRIPTOR_FIELDS),):
        raise ValueError(
            f"transition_descriptor must have {len(TRANSITION_DESCRIPTOR_FIELDS)} values, got {descriptor.shape}."
        )
    if not np.isfinite(descriptor).all():
        raise ValueError("transition_descriptor contains non-finite values.")
    events = descriptor[CONTINUOUS_DESCRIPTOR_DIM:]
    if not np.all(np.isin(events, (-1.0, 0.0, 1.0))):
        raise ValueError("Contact, gripper, and target-motion events must use fixed -1/0/1 coding.")
    return descriptor


def fit_descriptor_standardizer(train_descriptors: np.ndarray) -> DescriptorStandardizer:
    values = np.asarray(train_descriptors, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != len(TRANSITION_DESCRIPTOR_FIELDS):
        raise ValueError(
            f"train_descriptors must be [N,{len(TRANSITION_DESCRIPTOR_FIELDS)}], got {values.shape}."
        )
    mean = np.zeros(values.shape[1], dtype=np.float64)
    scale = np.ones(values.shape[1], dtype=np.float64)
    mean[:CONTINUOUS_DESCRIPTOR_DIM] = values[:, :CONTINUOUS_DESCRIPTOR_DIM].mean(axis=0)
    scale[:CONTINUOUS_DESCRIPTOR_DIM] = values[:, :CONTINUOUS_DESCRIPTOR_DIM].std(axis=0, ddof=0)
    scale[scale < 1e-12] = 1.0
    return DescriptorStandardizer(mean=mean, scale=scale)


def standardize_descriptors(values: np.ndarray, standardizer: DescriptorStandardizer) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != standardizer.mean.size:
        raise ValueError("Descriptor dimension does not match the train-split standardizer.")
    return (values - standardizer.mean) / standardizer.scale


def assign_base_state_splits(
    task_base_pairs: Iterable[tuple[Any, Any]],
    *,
    train_count: int = 12,
    validation_count: int = 4,
    test_count: int = 4,
    seed: int = 0,
) -> dict[tuple[Any, Any], str]:
    """Assign every base state and all of its variants to one deterministic split."""
    by_task: dict[Any, list[Any]] = defaultdict(list)
    for task, base_state in set(task_base_pairs):
        by_task[task].append(base_state)
    expected = int(train_count) + int(validation_count) + int(test_count)
    result: dict[tuple[Any, Any], str] = {}
    for task in sorted(by_task, key=str):
        states = sorted(by_task[task], key=str)
        if len(states) != expected:
            raise ValueError(f"Task {task!r} must have exactly {expected} base states, got {len(states)}.")
        task_seed = int.from_bytes(hashlib.sha256(f"{seed}:{task}".encode()).digest()[:8], "little")
        shuffled = list(np.asarray(states, dtype=object)[np.random.default_rng(task_seed).permutation(len(states))])
        for index, state in enumerate(shuffled):
            split = "train" if index < train_count else "validation" if index < train_count + validation_count else "test"
            result[(task, state)] = split
    return result


def audit_matched_grid(
    records: Sequence[Mapping[str, Any]],
    *,
    expected_tasks: Sequence[Any] = (0, 1, 2, 4, 6),
    transitions_per_state: int = 3,
    backgrounds_per_transition: int = 4,
    expected_seeds: Sequence[int] = (0, 1, 2, 3),
    expected_split_counts: Mapping[str, int] | None = None,
    require_rerender_digests: bool = True,
) -> dict[str, Any]:
    """Validate the Cartesian grid, grouped splits, descriptors, and rerender invariants."""
    if not records:
        raise ValueError("Matched-grid audit received no records.")
    if expected_split_counts is None:
        expected_split_counts = {"train": 12, "validation": 4, "test": 4}
    errors: list[str] = []
    sample_ids: set[Any] = set()
    base_splits: dict[tuple[Any, Any], set[str]] = defaultdict(set)
    grid: dict[tuple[Any, Any, Any], set[Any]] = defaultdict(set)
    transitions: dict[tuple[Any, Any], set[Any]] = defaultdict(set)
    seeds: dict[tuple[Any, Any, Any, Any], set[int]] = defaultdict(set)
    rerender_values: dict[tuple[Any, Any, Any], dict[str, set[Any]]] = defaultdict(
        lambda: {name: set() for name in RERENDER_INVARIANTS}
    )

    for index, row in enumerate(records):
        missing = [column for column in REQUIRED_COLUMNS if column not in row]
        if missing:
            errors.append(f"row {index} missing columns {missing}")
            continue
        sample_id = row["sample_id"]
        if sample_id in sample_ids:
            errors.append(f"duplicate sample_id {sample_id!r}")
        sample_ids.add(sample_id)
        task = row["task_id"]
        state = row["base_state_id"]
        transition = row["transition_id"]
        background = row["background_id"]
        split = str(row["split"])
        seed = int(row["seed"])
        base_splits[(task, state)].add(split)
        transitions[(task, state)].add(transition)
        grid[(task, state, transition)].add(background)
        seeds[(task, state, transition, background)].add(seed)
        try:
            transition_descriptor(row)
        except ValueError as error:
            errors.append(f"row {index}: {error}")
        for name in RERENDER_INVARIANTS:
            if name not in row:
                if require_rerender_digests:
                    errors.append(f"row {index} missing rerender invariant {name!r}")
            else:
                rerender_values[(task, state, transition)][name].add(row[name])

    for base, split_values in base_splits.items():
        if len(split_values) != 1:
            errors.append(f"base state {base!r} crosses splits: {sorted(split_values)}")
    for base, transition_values in transitions.items():
        if len(transition_values) != transitions_per_state:
            errors.append(
                f"base state {base!r} has {len(transition_values)} transitions, expected {transitions_per_state}"
            )
    for key, background_values in grid.items():
        if len(background_values) != backgrounds_per_transition:
            errors.append(
                f"transition cell {key!r} has {len(background_values)} backgrounds, expected {backgrounds_per_transition}"
            )
    expected_seed_set = {int(seed) for seed in expected_seeds}
    for key, seed_values in seeds.items():
        if seed_values != expected_seed_set:
            errors.append(f"grid cell {key!r} has seeds {sorted(seed_values)}, expected {sorted(expected_seed_set)}")
    for key, values_by_name in rerender_values.items():
        for name, values in values_by_name.items():
            if values and len(values) != 1:
                errors.append(f"rerender changed {name} for transition {key!r}")

    task_set = {row.get("task_id") for row in records}
    if task_set != set(expected_tasks):
        errors.append(f"tasks are {sorted(task_set, key=str)}, expected {sorted(expected_tasks, key=str)}")
    for task in expected_tasks:
        counts = defaultdict(int)
        for (base_task, _state), split_values in base_splits.items():
            if base_task == task and len(split_values) == 1:
                counts[next(iter(split_values))] += 1
        if dict(counts) != dict(expected_split_counts):
            errors.append(f"task {task!r} split counts are {dict(counts)}, expected {dict(expected_split_counts)}")

    if errors:
        preview = "\n".join(f"- {error}" for error in errors[:30])
        suffix = "" if len(errors) <= 30 else f"\n- ... {len(errors) - 30} more"
        raise ValueError(f"Matched-grid audit failed with {len(errors)} error(s):\n{preview}{suffix}")
    return {
        "status": "passed",
        "row_count": len(records),
        "sample_count": len(sample_ids),
        "task_count": len(task_set),
        "base_state_count": len(base_splits),
        "transition_cell_count": len(grid),
        "background_cell_count": len(seeds),
        "seeds": sorted(expected_seed_set),
        "descriptor_fields": list(TRANSITION_DESCRIPTOR_FIELDS),
    }
