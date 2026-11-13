"""Physics-preserving LIBERO replay utilities for matched visual rerenders."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np

from .matched_grid import stable_digest


_BACKGROUND_GEOM_TERMS = ("floor", "table", "wall")
_NON_OBJECT_BODY_TERMS = (
    "world",
    "robot",
    "gripper",
    "eef",
    "mount",
    "camera",
    "floor",
    "table",
    "wall",
)


@dataclass
class VisualSnapshot:
    arrays: dict[str, np.ndarray]


@dataclass
class RolloutTrace:
    states: list[np.ndarray]
    qpos: np.ndarray
    qvel: np.ndarray
    body_positions: np.ndarray
    body_rotations: np.ndarray
    contacts: list[tuple[tuple[str, str], ...]]
    ee_positions: np.ndarray
    ee_rotations: np.ndarray
    gripper: np.ndarray
    body_names: tuple[str, ...]


def build_action_variants(actions: np.ndarray, *, epsilon: float = 0.05, timing_shift: int = 2) -> list[np.ndarray]:
    """Create demonstrated, direction, and contact-timing variants within [-1, 1]."""
    base = np.asarray(actions, dtype=np.float64)
    if base.ndim != 2 or base.shape[1] < 7 or base.shape[0] < 4:
        raise ValueError(f"actions must be [H,>=7] with H>=4, got {base.shape}.")
    if not np.isfinite(base).all():
        raise ValueError("actions contain non-finite values.")
    demonstrated = np.clip(base, -1.0, 1.0)
    direction = demonstrated.copy()
    prefix = slice(0, max(1, len(direction) // 2))
    direction[prefix, 0] = np.clip(direction[prefix, 0] + float(epsilon), -1.0, 1.0)
    if np.array_equal(direction, demonstrated):
        direction[prefix, 0] = np.clip(demonstrated[prefix, 0] - float(epsilon), -1.0, 1.0)
    contact = demonstrated.copy()
    shift = max(1, min(int(timing_shift), len(contact) - 1))
    contact[:, 6] = np.concatenate([np.repeat(contact[0, 6], shift), contact[:-shift, 6]])
    center = len(contact) // 2
    contact[max(0, center - shift) : min(len(contact), center + shift + 1), :3] *= 0.5
    if np.array_equal(contact, demonstrated):
        contact[center, 1] = np.clip(contact[center, 1] + float(epsilon), -1.0, 1.0)
        if np.array_equal(contact, demonstrated):
            contact[center, 1] = np.clip(demonstrated[center, 1] - float(epsilon), -1.0, 1.0)
    variants = [demonstrated, direction, contact]
    if any(np.array_equal(variants[i], variants[j]) for i in range(3) for j in range(i + 1, 3)):
        raise ValueError("Action interventions collapsed; provide a less saturated demonstrated trajectory.")
    return [value.astype(np.float32) for value in variants]


def snapshot_visual_state(model: Any) -> VisualSnapshot:
    arrays: dict[str, np.ndarray] = {}
    for name in ("geom_rgba", "mat_rgba", "light_ambient", "light_diffuse", "light_specular"):
        if hasattr(model, name):
            arrays[name] = np.asarray(getattr(model, name)).copy()
    if "geom_rgba" not in arrays:
        raise ValueError("MuJoCo model does not expose geom_rgba; visual-only rerender is unavailable.")
    return VisualSnapshot(arrays=arrays)


def restore_visual_state(model: Any, snapshot: VisualSnapshot) -> None:
    for name, value in snapshot.arrays.items():
        np.copyto(np.asarray(getattr(model, name)), value)


def apply_visual_variant(model: Any, snapshot: VisualSnapshot, variant: int) -> dict[str, Any]:
    """Apply one of four visual-only variants without touching physics fields."""
    restore_visual_state(model, snapshot)
    variant = int(variant)
    if variant not in (0, 1, 2, 3):
        raise ValueError(f"background variant must be in [0,3], got {variant}.")
    geom_names = tuple(_model_names(model, "geom"))
    geom_ids = [
        index
        for index, name in enumerate(geom_names)
        if any(term in name.lower() for term in _BACKGROUND_GEOM_TERMS)
    ]
    if variant and not geom_ids:
        raise RuntimeError("No floor/table/wall geoms found; refusing to mutate task objects as background.")
    if variant in (1, 2):
        tint = np.asarray([0.72, 0.88, 1.18] if variant == 1 else [1.18, 0.88, 0.68])
        rgba = np.asarray(model.geom_rgba)
        rgba[geom_ids, :3] = np.clip(rgba[geom_ids, :3] * tint[None], 0.0, 1.0)
    elif variant == 3:
        if hasattr(model, "light_ambient"):
            ambient = np.asarray(model.light_ambient)
            ambient[...] = np.clip(snapshot.arrays["light_ambient"] * np.asarray([0.65, 0.8, 1.15]), 0.0, 1.0)
        if hasattr(model, "light_diffuse"):
            diffuse = np.asarray(model.light_diffuse)
            diffuse[...] = np.clip(snapshot.arrays["light_diffuse"] * 0.72, 0.0, 1.0)
        rgba = np.asarray(model.geom_rgba)
        rgba[geom_ids, :3] = np.clip(rgba[geom_ids, :3] * 0.82, 0.0, 1.0)
    return {"variant": variant, "background_geom_ids": geom_ids, "background_geom_names": [geom_names[i] for i in geom_ids]}


def rollout_actions(
    env: Any,
    initial_state: np.ndarray,
    actions: np.ndarray,
    *,
    warmup_steps: int = 5,
    dummy_action: Sequence[float] = (0, 0, 0, 0, 0, 0, -1),
) -> RolloutTrace:
    env.reset()
    obs = env.set_init_state(initial_state)
    for _ in range(int(warmup_steps)):
        obs, _, done, _ = env.step(np.asarray(dummy_action, dtype=np.float32))
        if done:
            raise RuntimeError("Environment terminated during warmup.")
    frames = [_capture_frame(env, obs)]
    for action in np.asarray(actions, dtype=np.float32):
        obs, _, done, _ = env.step(action)
        frames.append(_capture_frame(env, obs))
        if done and len(frames) != len(actions) + 1:
            raise RuntimeError("Environment terminated before the requested action horizon completed.")
    return _stack_frames(frames)


def render_trace(env: Any, trace: RolloutTrace, *, sample_stride: int = 4) -> tuple[list[Mapping[str, Any]], dict[str, str]]:
    if int(sample_stride) <= 0:
        raise ValueError("sample_stride must be positive.")
    observations: list[Mapping[str, Any]] = []
    replay_qpos: list[np.ndarray] = []
    replay_qvel: list[np.ndarray] = []
    indices = list(range(0, len(trace.states), int(sample_stride)))
    if indices[-1] != len(trace.states) - 1:
        indices.append(len(trace.states) - 1)
    for index in indices:
        observations.append(_restore_and_observe(env, trace.states[index]))
        replay_qpos.append(np.asarray(env.sim.data.qpos).copy())
        replay_qvel.append(np.asarray(env.sim.data.qvel).copy())
    expected_qpos = trace.qpos[indices]
    expected_qvel = trace.qvel[indices]
    if not np.array_equal(np.stack(replay_qpos), expected_qpos):
        raise RuntimeError("Visual rerender changed or failed to restore qpos exactly.")
    if not np.array_equal(np.stack(replay_qvel), expected_qvel):
        raise RuntimeError("Visual rerender changed or failed to restore qvel exactly.")
    return observations, {
        "replay_qpos_digest": stable_digest(np.stack(replay_qpos)),
        "replay_qvel_digest": stable_digest(np.stack(replay_qvel)),
    }


def trace_audit(trace: RolloutTrace) -> dict[str, str]:
    object_ids = _object_body_ids(trace.body_names)
    object_pose = np.concatenate(
        [trace.body_positions[:, object_ids], trace.body_rotations[:, object_ids].reshape(len(trace.states), len(object_ids), 9)],
        axis=-1,
    )
    gripper_delta = float(np.mean(trace.gripper[-1]) - np.mean(trace.gripper[0]))
    return {
        "state_delta_digest": stable_digest(np.concatenate([trace.qpos - trace.qpos[:1], trace.qvel - trace.qvel[:1]], axis=1)),
        "object_pose_trajectory_digest": stable_digest(object_pose),
        "contact_trace_digest": stable_digest(trace.contacts),
        "gripper_event_digest": stable_digest(_event_code(gripper_delta)),
        "qpos_trajectory_digest": stable_digest(trace.qpos),
        "qvel_trajectory_digest": stable_digest(trace.qvel),
    }


def transition_descriptor(trace: RolloutTrace, *, motion_threshold: float = 1e-3) -> list[float]:
    object_ids = _object_body_ids(trace.body_names)
    displacements = np.linalg.norm(trace.body_positions[-1, object_ids] - trace.body_positions[0, object_ids], axis=1)
    object_id = object_ids[int(np.argmax(displacements))]
    object_dp = trace.body_positions[-1, object_id] - trace.body_positions[0, object_id]
    object_dr = _rotation_log(trace.body_rotations[-1, object_id] @ trace.body_rotations[0, object_id].T)
    ee_dp = trace.ee_positions[-1] - trace.ee_positions[0]
    ee_dr = _rotation_log(trace.ee_rotations[-1] @ trace.ee_rotations[0].T)
    initial_contacts, final_contacts = set(trace.contacts[0]), set(trace.contacts[-1])
    contact_on = 1.0 if final_contacts - initial_contacts else 0.0
    contact_off = 1.0 if initial_contacts - final_contacts else 0.0
    gripper_event = float(_event_code(float(np.mean(trace.gripper[-1]) - np.mean(trace.gripper[0]))))
    target_motion = 1.0 if float(displacements.max()) > float(motion_threshold) else 0.0
    return [
        *object_dp.tolist(),
        *object_dr.tolist(),
        *ee_dp.tolist(),
        *ee_dr.tolist(),
        contact_on,
        contact_off,
        gripper_event,
        target_motion,
    ]


def _capture_frame(env: Any, obs: Mapping[str, Any]) -> dict[str, Any]:
    sim = env.sim
    state = sim.get_state().flatten() if hasattr(sim.get_state(), "flatten") else np.asarray(sim.get_state())
    body_names = tuple(_model_names(sim.model, "body"))
    return {
        "state": np.asarray(state).copy(),
        "qpos": np.asarray(sim.data.qpos).copy(),
        "qvel": np.asarray(sim.data.qvel).copy(),
        "body_positions": np.asarray(sim.data.body_xpos).copy(),
        "body_rotations": np.asarray(sim.data.body_xmat).reshape(-1, 3, 3).copy(),
        "contacts": _contact_pairs(sim),
        "ee_position": np.asarray(obs["robot0_eef_pos"]).copy(),
        "ee_rotation": _quat_to_matrix(np.asarray(obs["robot0_eef_quat"])),
        "gripper": np.asarray(obs["robot0_gripper_qpos"]).copy(),
        "body_names": body_names,
    }


def _stack_frames(frames: Sequence[Mapping[str, Any]]) -> RolloutTrace:
    names = tuple(frames[0]["body_names"])
    if any(tuple(frame["body_names"]) != names for frame in frames):
        raise RuntimeError("MuJoCo body layout changed during rollout.")
    return RolloutTrace(
        states=[np.asarray(frame["state"]).copy() for frame in frames],
        qpos=np.stack([frame["qpos"] for frame in frames]),
        qvel=np.stack([frame["qvel"] for frame in frames]),
        body_positions=np.stack([frame["body_positions"] for frame in frames]),
        body_rotations=np.stack([frame["body_rotations"] for frame in frames]),
        contacts=[tuple(frame["contacts"]) for frame in frames],
        ee_positions=np.stack([frame["ee_position"] for frame in frames]),
        ee_rotations=np.stack([frame["ee_rotation"] for frame in frames]),
        gripper=np.stack([frame["gripper"] for frame in frames]),
        body_names=names,
    )


def _restore_flat_state(env: Any, state: np.ndarray) -> None:
    sim = env.sim
    if not hasattr(sim, "set_state_from_flattened"):
        raise RuntimeError("LIBERO sim does not expose set_state_from_flattened.")
    sim.set_state_from_flattened(np.asarray(state))
    sim.forward()


def _restore_and_observe(env: Any, state: np.ndarray) -> Mapping[str, Any]:
    regenerate = getattr(env, "regenerate_obs_from_state", None)
    if callable(regenerate):
        return regenerate(np.asarray(state))
    _restore_flat_state(env, state)
    get_observations = getattr(env, "_get_observations", None)
    if not callable(get_observations):
        get_observations = getattr(getattr(env, "env", None), "_get_observations", None)
    if not callable(get_observations):
        raise RuntimeError("LIBERO environment does not expose an observation regeneration API.")
    return get_observations()


def _contact_pairs(sim: Any) -> tuple[tuple[str, str], ...]:
    pairs: list[tuple[str, str]] = []
    for index in range(int(sim.data.ncon)):
        contact = sim.data.contact[index]
        names = sorted((_id_to_name(sim.model, "geom", int(contact.geom1)), _id_to_name(sim.model, "geom", int(contact.geom2))))
        pairs.append((names[0], names[1]))
    return tuple(sorted(set(pairs)))


def _model_names(model: Any, kind: str) -> list[str]:
    count = int(getattr(model, f"n{kind}"))
    return [_id_to_name(model, kind, index) for index in range(count)]


def _id_to_name(model: Any, kind: str, index: int) -> str:
    fn = getattr(model, f"{kind}_id2name", None)
    if callable(fn):
        return str(fn(index) or f"{kind}_{index}")
    names = getattr(model, f"{kind}_names", None)
    return str(names[index] if names is not None else f"{kind}_{index}")


def _object_body_ids(names: Sequence[str]) -> list[int]:
    result = [index for index, name in enumerate(names) if not any(term in name.lower() for term in _NON_OBJECT_BODY_TERMS)]
    if not result:
        raise RuntimeError("No non-robot object bodies were found for the transition descriptor.")
    return result


def _event_code(value: float, threshold: float = 1e-3) -> int:
    return 1 if value > threshold else -1 if value < -threshold else 0


def _quat_to_matrix(quat: np.ndarray) -> np.ndarray:
    x, y, z, w = np.asarray(quat, dtype=np.float64).reshape(4)
    norm = np.linalg.norm([w, x, y, z])
    if norm < 1e-12:
        return np.eye(3)
    w, x, y, z = np.asarray([w, x, y, z]) / norm
    return np.asarray(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def _rotation_log(rotation: np.ndarray) -> np.ndarray:
    rotation = np.asarray(rotation, dtype=np.float64).reshape(3, 3)
    angle = float(np.arccos(np.clip((np.trace(rotation) - 1.0) / 2.0, -1.0, 1.0)))
    if angle < 1e-8:
        return np.zeros(3, dtype=np.float64)
    axis = np.asarray([rotation[2, 1] - rotation[1, 2], rotation[0, 2] - rotation[2, 0], rotation[1, 0] - rotation[0, 1]])
    axis /= max(2.0 * np.sin(angle), 1e-12)
    return axis * angle
