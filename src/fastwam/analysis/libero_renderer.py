"""Explicit renderer setup and diagnostics for headless LIBERO collection."""

from __future__ import annotations

import os
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any


_BACKEND_ENV = {
    "egl": {"MUJOCO_GL": "egl", "PYOPENGL_PLATFORM": "egl"},
    "osmesa": {
        "MUJOCO_GL": "osmesa",
        "PYOPENGL_PLATFORM": "osmesa",
        "LIBGL_ALWAYS_SOFTWARE": "1",
    },
}


def configure_renderer(backend: str) -> dict[str, Any]:
    """Configure a renderer before any OpenGL or MuJoCo renderer import."""
    backend = str(backend).lower()
    if backend == "environment":
        return renderer_contract(backend)
    if backend not in _BACKEND_ENV:
        raise ValueError(f"renderer backend must be one of environment/egl/osmesa, got {backend!r}.")
    imported = sorted(
        name
        for name in sys.modules
        if name == "OpenGL" or name.startswith("OpenGL.") or name.startswith("mujoco.egl")
    )
    if imported:
        raise RuntimeError(
            "Renderer must be configured before importing OpenGL/MuJoCo EGL modules; "
            f"already imported: {imported[:5]}."
        )
    expected = _BACKEND_ENV[backend]
    conflicts = {
        name: os.environ[name]
        for name, value in expected.items()
        if name in os.environ and os.environ[name] != value
    }
    if conflicts:
        raise RuntimeError(
            f"Renderer backend {backend!r} conflicts with existing environment values: {conflicts}."
        )
    os.environ.update(expected)
    return renderer_contract(backend)


def renderer_contract(requested_backend: str) -> dict[str, Any]:
    return {
        "requested_backend": str(requested_backend),
        "environment": {
            name: os.environ.get(name)
            for name in ("MUJOCO_GL", "PYOPENGL_PLATFORM", "LIBGL_ALWAYS_SOFTWARE", "DISPLAY")
        },
    }


def load_benchmark_init_states(suite: Any, task_id: int) -> Any:
    """Load trusted LIBERO benchmark states across PyTorch 2.6's default change."""
    import torch
    from libero.libero import get_libero_path

    task = suite.get_task(int(task_id))
    path = (
        Path(get_libero_path("init_states"))
        / task.problem_folder
        / task.init_states_file
    )
    if not path.is_file():
        raise FileNotFoundError(path)
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def observation_render_contract(observation: Mapping[str, Any]) -> dict[str, Any]:
    required = ("agentview_image", "robot0_eye_in_hand_image")
    missing = [name for name in required if name not in observation]
    if missing:
        raise RuntimeError(f"LIBERO observation is missing required camera images: {missing}.")
    images = {}
    for name in required:
        image = observation[name]
        shape = tuple(int(value) for value in image.shape)
        if len(shape) != 3 or shape[-1] != 3:
            raise RuntimeError(f"Camera {name!r} returned invalid image shape {shape}.")
        images[name] = {"shape": list(shape), "dtype": str(image.dtype)}
    return {"status": "passed", "images": images}
