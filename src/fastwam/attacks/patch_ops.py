from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
from typing import Any, Optional

import torch
import torch.nn.functional as F


ROBOTIC_ATTACK_LIBERO_PATCH_XY = {
    # Top-left coordinates on a 224x224 resized LIBERO agentview image.
    "libero_10": (5, 160),
    "libero_object": (30, 150),
    "libero_goal": (15, 158),
    "libero_spatial": (120, 160),
}


@dataclass(frozen=True)
class PatchPlacement:
    x: int
    y: int
    requested_x: int
    requested_y: int
    position_clipped: bool
    height: int
    width: int
    position_source: str

    def to_event(self) -> dict[str, Any]:
        return {
            "x": self.x,
            "y": self.y,
            "requested_x": self.requested_x,
            "requested_y": self.requested_y,
            "position_clipped": self.position_clipped,
            "height": self.height,
            "width": self.width,
            "position_source": self.position_source,
        }


def validate_patch_tensor(patch: torch.Tensor) -> torch.Tensor:
    if not torch.is_tensor(patch):
        raise TypeError(f"Expected patch tensor, got {type(patch)}.")
    if patch.ndim == 4 and patch.shape[0] == 1:
        patch = patch[0]
    if patch.ndim != 3 or patch.shape[0] != 3:
        raise ValueError(f"Expected learned patch shape [3,H,W], got {tuple(patch.shape)}.")
    if patch.shape[1] <= 0 or patch.shape[2] <= 0:
        raise ValueError(f"Patch spatial dimensions must be positive, got {tuple(patch.shape)}.")
    patch = patch.detach().to(dtype=torch.float32)
    if torch.isfinite(patch).logical_not().any():
        raise ValueError("Patch tensor contains NaN or Inf values.")
    if float(patch.max().item()) > 1.5:
        patch = patch / 255.0
    return patch.clamp(0.0, 1.0)


def load_patch_tensor(path: str | Path) -> torch.Tensor:
    patch_path = Path(os.path.expandvars(str(path))).expanduser()
    if not patch_path.exists():
        raise FileNotFoundError(f"Learned patch file does not exist: {patch_path}")
    payload = torch.load(str(patch_path), map_location="cpu")
    if isinstance(payload, dict):
        for key in ("patch", "patch_tensor", "state_dict"):
            value = payload.get(key)
            if torch.is_tensor(value):
                payload = value
                break
        else:
            raise ValueError(
                f"Patch payload dict in {patch_path} must contain a tensor under "
                "'patch' or 'patch_tensor'."
            )
    return validate_patch_tensor(payload)


def save_patch_tensor(path: str | Path, patch: torch.Tensor, *, step: Optional[int] = None) -> None:
    patch_path = Path(path)
    patch_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"patch": validate_patch_tensor(patch), "step": step}
    torch.save(payload, str(patch_path))


def resolve_patch_placement(
    *,
    image_h: int,
    image_w: int,
    patch_h: int,
    patch_w: int,
    task_suite_name: Optional[str] = None,
    location: str = "roboticattack",
    x: Optional[int] = None,
    y: Optional[int] = None,
    margin: int = 8,
    generator: Optional[torch.Generator] = None,
) -> PatchPlacement:
    location_key = str(location).strip().lower()
    has_custom_xy = x is not None or y is not None
    max_x = max(int(image_w) - int(patch_w), 0)
    max_y = max(int(image_h) - int(patch_h), 0)
    if has_custom_xy:
        if x is None or y is None:
            raise ValueError("Patch x and y must be set together.")
        requested_x, requested_y = int(x), int(y)
        source = "custom_xy"
    elif location_key == "roboticattack":
        if task_suite_name is None:
            raise ValueError("task_suite_name is required when location='roboticattack'.")
        suite = str(task_suite_name)
        if suite not in ROBOTIC_ATTACK_LIBERO_PATCH_XY:
            raise ValueError(
                f"No roboticAttack fixed patch coordinate for task suite {suite!r}; "
                "set x/y or use location='bottom_right' or 'center'."
            )
        requested_x, requested_y = ROBOTIC_ATTACK_LIBERO_PATCH_XY[suite]
        source = f"roboticattack_{suite}"
    elif location_key == "bottom_right":
        requested_x = int(image_w) - int(patch_w) - int(margin)
        requested_y = int(image_h) - int(patch_h) - int(margin)
        source = "bottom_right"
    elif location_key == "center":
        requested_x = (int(image_w) - int(patch_w)) // 2
        requested_y = (int(image_h) - int(patch_h)) // 2
        source = "center"
    elif location_key == "random":
        requested_x = int(torch.randint(max_x + 1, (), generator=generator).item())
        requested_y = int(torch.randint(max_y + 1, (), generator=generator).item())
        source = "random"
    else:
        raise ValueError(
            f"Unsupported patch location {location!r}; expected roboticattack, bottom_right, center, or random."
        )

    clipped_x = int(max(0, min(int(requested_x), max_x)))
    clipped_y = int(max(0, min(int(requested_y), max_y)))
    return PatchPlacement(
        x=clipped_x,
        y=clipped_y,
        requested_x=int(requested_x),
        requested_y=int(requested_y),
        position_clipped=(clipped_x != int(requested_x) or clipped_y != int(requested_y)),
        height=int(patch_h),
        width=int(patch_w),
        position_source=source,
    )


def _geometry_enabled(geometry: bool, angle: float, shx: float, shy: float, scale: float) -> bool:
    return bool(geometry) and (
        abs(float(angle)) > 1e-8
        or abs(float(shx)) > 1e-8
        or abs(float(shy)) > 1e-8
        or abs(float(scale) - 1.0) > 1e-8
    )


def transform_patch(
    patch: torch.Tensor,
    *,
    geometry: bool = False,
    angle: float = 0.0,
    shx: float = 0.0,
    shy: float = 0.0,
    scale: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    patch = patch.clamp(0.0, 1.0)
    if patch.ndim != 3 or patch.shape[0] != 3:
        raise ValueError(f"Expected patch shape [3,H,W], got {tuple(patch.shape)}.")

    mask = torch.ones((1, patch.shape[1], patch.shape[2]), dtype=patch.dtype, device=patch.device)
    if not _geometry_enabled(geometry, angle, shx, shy, scale):
        return patch, mask

    theta_angle = torch.tensor(float(angle), dtype=patch.dtype, device=patch.device)
    cos_a = torch.cos(theta_angle)
    sin_a = torch.sin(theta_angle)
    scale_t = torch.tensor(float(scale), dtype=patch.dtype, device=patch.device).clamp(min=1e-6)
    shx_t = torch.tensor(float(shx), dtype=patch.dtype, device=patch.device)
    shy_t = torch.tensor(float(shy), dtype=patch.dtype, device=patch.device)

    rotation = torch.stack(
        [
            torch.stack([cos_a, -sin_a]),
            torch.stack([sin_a, cos_a]),
        ]
    )
    shear = torch.stack(
        [
            torch.stack([torch.ones_like(shx_t), shx_t]),
            torch.stack([shy_t, torch.ones_like(shy_t)]),
        ]
    )
    matrix = scale_t * (shear @ rotation)
    theta_2x2 = torch.linalg.inv(matrix)
    theta = torch.zeros((1, 2, 3), dtype=patch.dtype, device=patch.device)
    theta[0, :, :2] = theta_2x2

    patch_in = patch.unsqueeze(0)
    mask_in = mask.unsqueeze(0)
    grid = F.affine_grid(theta, patch_in.shape, align_corners=False)
    patch_out = F.grid_sample(patch_in, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    mask_out = F.grid_sample(mask_in, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    return patch_out[0].clamp(0.0, 1.0), mask_out[0].clamp(0.0, 1.0)


def _patch_for_range(patch: torch.Tensor, value_range: str) -> torch.Tensor:
    range_key = str(value_range).strip().lower()
    if range_key in {"-1_1", "minus_one_one", "neg1_pos1"}:
        return patch * 2.0 - 1.0
    if range_key in {"0_1", "zero_one"}:
        return patch
    raise ValueError(f"Unsupported value_range={value_range!r}; expected '-1_1' or '0_1'.")


def apply_patch_to_video(
    video: torch.Tensor,
    patch: torch.Tensor,
    *,
    task_suite_name: Optional[str] = None,
    location: str = "roboticattack",
    x: Optional[int] = None,
    y: Optional[int] = None,
    margin: int = 8,
    frame_mode: str = "first",
    geometry: bool = False,
    angle: float = 0.0,
    shx: float = 0.0,
    shy: float = 0.0,
    scale: float = 1.0,
    value_range: str = "-1_1",
    return_mask: bool = False,
    generator: Optional[torch.Generator] = None,
) -> tuple[torch.Tensor, dict[str, Any]]:
    if video.ndim != 5 or video.shape[1] != 3:
        raise ValueError(f"Expected video shape [B,3,T,H,W], got {tuple(video.shape)}.")
    frame_key = str(frame_mode).strip().lower()
    if frame_key not in {"first", "all"}:
        raise ValueError(f"Unsupported frame_mode={frame_mode!r}; expected 'first' or 'all'.")

    patch = patch.to(device=video.device, dtype=torch.float32).clamp(0.0, 1.0)
    transformed_patch, transformed_mask = transform_patch(
        patch,
        geometry=geometry,
        angle=angle,
        shx=shx,
        shy=shy,
        scale=scale,
    )
    transformed_patch = _patch_for_range(transformed_patch, value_range).to(dtype=video.dtype)
    transformed_mask = transformed_mask.to(device=video.device, dtype=video.dtype)

    image_h, image_w = int(video.shape[-2]), int(video.shape[-1])
    patch_h, patch_w = int(transformed_patch.shape[-2]), int(transformed_patch.shape[-1])
    placement = resolve_patch_placement(
        image_h=image_h,
        image_w=image_w,
        patch_h=patch_h,
        patch_w=patch_w,
        task_suite_name=task_suite_name,
        location=location,
        x=x,
        y=y,
        margin=margin,
        generator=generator,
    )

    patched = video.clone()
    patch_mask = None
    if return_mask:
        patch_mask = torch.zeros(
            (video.shape[0], 1, video.shape[2], image_h, image_w),
            device=video.device,
            dtype=video.dtype,
        )
    y0, y1 = placement.y, placement.y + placement.height
    x0, x1 = placement.x, placement.x + placement.width
    if frame_key == "first":
        region = patched[:, :, 0, y0:y1, x0:x1]
        patch_view = transformed_patch.unsqueeze(0)
        mask_view = transformed_mask.unsqueeze(0)
        patched[:, :, 0, y0:y1, x0:x1] = region * (1.0 - mask_view) + patch_view * mask_view
        if patch_mask is not None:
            patch_mask[:, :, 0, y0:y1, x0:x1] = transformed_mask.unsqueeze(0)
    else:
        region = patched[:, :, :, y0:y1, x0:x1]
        patch_view = transformed_patch.unsqueeze(0).unsqueeze(2)
        mask_view = transformed_mask.unsqueeze(0).unsqueeze(2)
        patched[:, :, :, y0:y1, x0:x1] = region * (1.0 - mask_view) + patch_view * mask_view
        if patch_mask is not None:
            patch_mask[:, :, :, y0:y1, x0:x1] = transformed_mask.unsqueeze(0).unsqueeze(2)

    event = placement.to_event()
    event.update(
        {
            "geometry": bool(geometry),
            "angle": float(angle),
            "shx": float(shx),
            "shy": float(shy),
            "scale": float(scale),
            "frame_mode": frame_key,
        }
    )
    if patch_mask is not None:
        event["patch_mask"] = patch_mask
        event["patch_mask_shape"] = tuple(int(dim) for dim in patch_mask.shape)
    return patched, event


def apply_patch_to_uint8_image(
    image: Any,
    patch: torch.Tensor,
    *,
    task_suite_name: Optional[str] = None,
    location: str = "roboticattack",
    x: Optional[int] = None,
    y: Optional[int] = None,
    margin: int = 8,
    geometry: bool = False,
    angle: float = 0.0,
    shx: float = 0.0,
    shy: float = 0.0,
    scale: float = 1.0,
) -> tuple[Any, dict[str, Any]]:
    import numpy as np

    image_np = np.asarray(image)
    if image_np.ndim != 3 or image_np.shape[2] != 3:
        raise ValueError(f"Expected RGB uint8 image [H,W,3], got shape {tuple(image_np.shape)}.")
    image_tensor = (
        torch.as_tensor(image_np, dtype=torch.float32)
        .permute(2, 0, 1)
        .unsqueeze(0)
        .unsqueeze(2)
        / 255.0
    )
    patched, event = apply_patch_to_video(
        image_tensor,
        patch,
        task_suite_name=task_suite_name,
        location=location,
        x=x,
        y=y,
        margin=margin,
        frame_mode="first",
        geometry=geometry,
        angle=angle,
        shx=shx,
        shy=shy,
        scale=scale,
        value_range="0_1",
    )
    patched_np = (
        patched[0, :, 0]
        .detach()
        .clamp(0.0, 1.0)
        .permute(1, 2, 0)
        .mul(255.0)
        .round()
        .to(torch.uint8)
        .cpu()
        .numpy()
    )
    return patched_np, event
