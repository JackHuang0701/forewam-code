from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal, Optional, Union

import torch

from .video_slots import normalize_video_layout, video_slot_slices


@dataclass(frozen=True)
class SlotCacheOverride:
    layer: int
    slot_group: Literal["C", "R", "D", "F"]
    target: Literal["k", "v", "kv"] = "kv"
    mode: Literal["replace", "zero", "norm_random"] = "replace"
    donor_k: Optional[torch.Tensor] = None
    donor_v: Optional[torch.Tensor] = None
    seed: int = 0


CacheOverrideInput = Optional[
    Union[
        SlotCacheOverride,
        Mapping[str, Any],
        Sequence[Union[SlotCacheOverride, Mapping[str, Any]]],
    ]
]


def _normalize_override(value: Union[SlotCacheOverride, Mapping[str, Any]]) -> SlotCacheOverride:
    override = value if isinstance(value, SlotCacheOverride) else SlotCacheOverride(**dict(value))
    slot_group = str(override.slot_group).upper()
    target = str(override.target).lower()
    mode = str(override.mode).lower()
    if slot_group not in {"C", "R", "D", "F"}:
        raise ValueError(f"Unsupported cache override slot_group={override.slot_group!r}.")
    if target not in {"k", "v", "kv"}:
        raise ValueError(f"Unsupported cache override target={override.target!r}.")
    if mode not in {"replace", "zero", "norm_random"}:
        raise ValueError(f"Unsupported cache override mode={override.mode!r}.")
    return SlotCacheOverride(
        layer=int(override.layer),
        slot_group=slot_group,
        target=target,
        mode=mode,
        donor_k=override.donor_k,
        donor_v=override.donor_v,
        seed=int(override.seed),
    )


def _normalize_overrides(value: CacheOverrideInput) -> list[SlotCacheOverride]:
    if value is None:
        return []
    if isinstance(value, (SlotCacheOverride, Mapping)):
        return [_normalize_override(value)]
    return [_normalize_override(item) for item in value]


def _clone_cache(video_kv_cache: list[dict[str, torch.Tensor]]) -> list[dict[str, torch.Tensor]]:
    return [{key: tensor.clone() for key, tensor in layer.items()} for layer in video_kv_cache]


def _replacement_tensor(
    donor: Optional[torch.Tensor],
    *,
    reference: torch.Tensor,
    group_slice: slice,
    key: str,
) -> torch.Tensor:
    if donor is None:
        raise ValueError(f"replace mode requires donor_{key} for target {key!r}.")
    donor = donor.to(device=reference.device, dtype=reference.dtype)
    expected_group_shape = (
        int(reference.shape[0]),
        int(group_slice.stop - group_slice.start),
        int(reference.shape[2]),
    )
    if tuple(donor.shape) == tuple(reference.shape):
        donor = donor[:, group_slice, :]
    if tuple(donor.shape) != expected_group_shape:
        raise ValueError(
            f"donor_{key} must be a full cache tensor {tuple(reference.shape)} or slot-only tensor "
            f"{expected_group_shape}, got {tuple(donor.shape)}."
        )
    return donor


def apply_slot_cache_overrides(
    video_kv_cache: list[dict[str, torch.Tensor]],
    cache_override: CacheOverrideInput,
    *,
    tokens_per_frame: int,
    register_layout: Optional[Mapping[str, Any]] = None,
) -> tuple[list[dict[str, torch.Tensor]], dict[str, Any]]:
    """Apply exact C/R/D/F cache replacements without mutating the source cache."""
    overrides = _normalize_overrides(cache_override)
    if not overrides:
        return video_kv_cache, {"enabled": False, "overrides": []}
    if not video_kv_cache:
        raise ValueError("Cannot override an empty video K/V cache.")
    first = video_kv_cache[0]
    if "k" not in first or "v" not in first:
        raise ValueError("Every video cache layer must contain 'k' and 'v'.")
    seq_len = int(first["k"].shape[1])
    layout = normalize_video_layout(
        seq_len=seq_len,
        tokens_per_frame=tokens_per_frame,
        register_layout=register_layout,
    )
    slices = video_slot_slices(layout)
    cache = _clone_cache(video_kv_cache)
    metadata: list[dict[str, Any]] = []

    for override in overrides:
        if override.layer < 0 or override.layer >= len(cache):
            raise ValueError(
                f"Cache override layer {override.layer} is outside [0, {len(cache) - 1}]."
            )
        group_slice = slices[override.slot_group]
        if group_slice.start == group_slice.stop:
            raise ValueError(
                f"Cache override targets empty slot group {override.slot_group!r} in layout {layout}."
            )
        keys = ("k", "v") if override.target == "kv" else (override.target,)
        layer_cache = cache[override.layer]
        for key in keys:
            if key not in layer_cache:
                raise ValueError(f"video_kv_cache[{override.layer}] is missing {key!r}.")
            tensor = layer_cache[key]
            if tensor.ndim != 3 or int(tensor.shape[1]) != seq_len:
                raise ValueError(
                    f"video_kv_cache[{override.layer}][{key!r}] must be [B,{seq_len},D], "
                    f"got {tuple(tensor.shape)}."
                )
            if override.mode == "replace":
                donor = override.donor_k if key == "k" else override.donor_v
                tensor[:, group_slice, :] = _replacement_tensor(
                    donor,
                    reference=tensor,
                    group_slice=group_slice,
                    key=key,
                )
            elif override.mode == "zero":
                tensor[:, group_slice, :] = 0
            else:
                generator = torch.Generator(device=tensor.device).manual_seed(
                    override.seed + 1009 * override.layer + (0 if key == "k" else 1)
                )
                reference = tensor[:, group_slice, :]
                noise = torch.randn(
                    reference.shape,
                    generator=generator,
                    device=tensor.device,
                    dtype=tensor.dtype,
                )
                # Match each slot's source norm while randomizing direction;
                # this is a stronger nuisance control than zeroing or rescaling.
                noise_norm = noise.float().norm(dim=-1, keepdim=True).clamp(min=1e-6)
                source_norm = reference.float().norm(dim=-1, keepdim=True)
                tensor[:, group_slice, :] = (noise.float() / noise_norm * source_norm).to(reference.dtype)
        metadata.append(
            {
                "layer": override.layer,
                "slot_group": override.slot_group,
                "target": override.target,
                "mode": override.mode,
                "seed": override.seed,
                "slice": [int(group_slice.start), int(group_slice.stop)],
                "shape": list(layer_cache["k"].shape),
                "dtype": str(layer_cache["k"].dtype),
            }
        )
    return cache, {"enabled": True, "layout": layout, "overrides": metadata}
