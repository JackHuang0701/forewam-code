"""2026-06-14 LIBERO K/V intervention utilities.

This module is intentionally dated so daily mechanism-probing code can be
tracked separately from the main FastWAM implementation.
"""

from __future__ import annotations

from typing import Any, Optional

import torch


def _to_plain_dict(cfg: Optional[Any]) -> dict[str, Any]:
    if cfg is None:
        return {}
    if isinstance(cfg, dict):
        return dict(cfg)
    # OmegaConf DictConfig supports keys()/__getitem__ without importing omegaconf.
    if hasattr(cfg, "keys"):
        return {str(k): cfg[k] for k in cfg.keys()}
    raise TypeError(f"kv_intervention must be dict-like, got {type(cfg)}")


def normalize_kv_intervention_20260614(cfg: Optional[Any]) -> dict[str, Any]:
    """Return a validated intervention config with defaults."""
    raw = _to_plain_dict(cfg)
    mode = str(raw.get("mode", "none")).strip().lower()
    enabled = bool(raw.get("enabled", mode not in {"", "none", "full", "off", "false"}))
    if not enabled:
        mode = "none"

    aliases = {
        "full": "none",
        "off": "none",
        "zero": "zero_first_frame_kv",
        "zero_ff": "zero_first_frame_kv",
        "zero_first_frame": "zero_first_frame_kv",
        "mean": "mean_first_frame_kv",
        "mean_ff": "mean_first_frame_kv",
        "shuffle_batch": "shuffle_batch_first_frame_kv",
        "shuffle_spatial": "shuffle_spatial_first_frame_kv",
        "random": "random_same_number_tokens",
        "random_tokens": "random_same_number_tokens",
    }
    mode = aliases.get(mode, mode)
    valid_modes = {
        "none",
        "zero_first_frame_kv",
        "mean_first_frame_kv",
        "shuffle_spatial_first_frame_kv",
        "shuffle_batch_first_frame_kv",
        "random_same_number_tokens",
    }
    if mode not in valid_modes:
        raise ValueError(f"Unsupported kv_intervention mode {mode!r}; expected one of {sorted(valid_modes)}")

    target = str(raw.get("target", "kv")).strip().lower()
    if target not in {"k", "v", "kv"}:
        raise ValueError(f"kv_intervention.target must be one of ['k', 'v', 'kv'], got {target!r}")

    layers = raw.get("layers", "all")
    if layers != "all" and not isinstance(layers, (list, tuple)):
        layers = [int(layers)]

    token_fraction = float(raw.get("token_fraction", 1.0))
    if token_fraction <= 0 or token_fraction > 1:
        raise ValueError(f"kv_intervention.token_fraction must be in (0, 1], got {token_fraction}")

    fallback = str(raw.get("batch_fallback", "spatial_shuffle")).strip().lower()
    if fallback not in {"none", "zero", "mean", "spatial_shuffle"}:
        raise ValueError(
            "kv_intervention.batch_fallback must be one of "
            "['none', 'zero', 'mean', 'spatial_shuffle']."
        )

    return {
        "enabled": enabled,
        "mode": mode,
        "target": target,
        "layers": layers,
        "token_fraction": token_fraction,
        "seed": raw.get("seed", None),
        "clone_cache": bool(raw.get("clone_cache", True)),
        "batch_fallback": fallback,
    }


def _selected_layers(num_layers: int, layers: Any) -> list[int]:
    if layers == "all":
        return list(range(num_layers))
    out = []
    for layer in layers:
        idx = int(layer)
        if idx < 0:
            idx += num_layers
        if idx < 0 or idx >= num_layers:
            raise ValueError(f"kv_intervention layer index {layer} is outside [0, {num_layers - 1}]")
        out.append(idx)
    return sorted(set(out))


def _maybe_clone_cache(video_kv_cache: list[dict[str, torch.Tensor]], clone_cache: bool) -> list[dict[str, torch.Tensor]]:
    if not clone_cache:
        return video_kv_cache
    cloned: list[dict[str, torch.Tensor]] = []
    for layer_cache in video_kv_cache:
        cloned.append({key: value.clone() if torch.is_tensor(value) else value for key, value in layer_cache.items()})
    return cloned


def _make_generator(seed: Optional[Any], device: torch.device) -> Optional[torch.Generator]:
    if seed is None:
        return None
    # CUDA generators work only on CUDA devices; CPU generator is accepted for CPU tensors.
    gen_device = device.type if device.type == "cuda" else "cpu"
    return torch.Generator(device=gen_device).manual_seed(int(seed))


def _randperm(n: int, device: torch.device, generator: Optional[torch.Generator]) -> torch.Tensor:
    if generator is None:
        return torch.randperm(n, device=device)
    return torch.randperm(n, device=device, generator=generator)


def _target_keys(target: str) -> tuple[str, ...]:
    if target == "k":
        return ("k",)
    if target == "v":
        return ("v",)
    return ("k", "v")


def apply_kv_intervention_20260614(
    video_kv_cache: list[dict[str, torch.Tensor]],
    cfg: Optional[Any],
    *,
    first_frame_tokens: int,
) -> tuple[list[dict[str, torch.Tensor]], dict[str, Any]]:
    """Apply an inference-time K/V intervention to a layer-wise video cache.

    The cache may contain current and future video tokens. `first_frame_tokens`
    explicitly limits first-frame interventions to the current-frame prefix.
    """
    norm = normalize_kv_intervention_20260614(cfg)
    if not norm["enabled"] or norm["mode"] == "none":
        return video_kv_cache, {"enabled": False, "mode": "none"}
    if len(video_kv_cache) == 0:
        raise ValueError("Cannot apply kv_intervention to an empty video_kv_cache.")

    sample = video_kv_cache[0].get("k")
    if sample is None:
        raise ValueError("video_kv_cache entries must contain key 'k'.")
    batch_size, seq_len = int(sample.shape[0]), int(sample.shape[1])
    first_n = min(int(first_frame_tokens), seq_len)
    if first_n <= 0:
        raise ValueError(f"first_frame_tokens must be positive, got {first_frame_tokens}.")

    cache = _maybe_clone_cache(video_kv_cache, bool(norm["clone_cache"]))
    layers = _selected_layers(len(cache), norm["layers"])
    generator = _make_generator(norm["seed"], sample.device)
    target_keys = _target_keys(str(norm["target"]))
    token_count = max(1, int(round(first_n * float(norm["token_fraction"]))))

    meta: dict[str, Any] = {
        "enabled": True,
        "mode": norm["mode"],
        "target": norm["target"],
        "layers": layers,
        "first_frame_tokens": first_n,
        "seq_len": seq_len,
        "batch_size": batch_size,
        "token_fraction": norm["token_fraction"],
        "token_count": token_count,
        "batch_fallback_used": None,
    }

    mode = str(norm["mode"])
    for layer_idx in layers:
        layer_cache = cache[layer_idx]
        for key in target_keys:
            tensor = layer_cache[key]
            if mode == "zero_first_frame_kv":
                tensor[:, :first_n, :] = 0
            elif mode == "mean_first_frame_kv":
                mean_value = tensor[:, :first_n, :].mean(dim=1, keepdim=True)
                tensor[:, :first_n, :] = mean_value
            elif mode == "shuffle_spatial_first_frame_kv":
                perm = _randperm(first_n, tensor.device, generator)
                tensor[:, :first_n, :] = tensor[:, perm, :]
            elif mode == "shuffle_batch_first_frame_kv":
                if batch_size > 1:
                    perm_b = _randperm(batch_size, tensor.device, generator)
                    tensor[:, :first_n, :] = tensor[perm_b, :first_n, :]
                else:
                    fallback = str(norm["batch_fallback"])
                    meta["batch_fallback_used"] = fallback
                    if fallback == "none":
                        continue
                    if fallback == "zero":
                        tensor[:, :first_n, :] = 0
                    elif fallback == "mean":
                        mean_value = tensor[:, :first_n, :].mean(dim=1, keepdim=True)
                        tensor[:, :first_n, :] = mean_value
                    else:
                        perm = _randperm(first_n, tensor.device, generator)
                        tensor[:, :first_n, :] = tensor[:, perm, :]
            elif mode == "random_same_number_tokens":
                perm = _randperm(seq_len, tensor.device, generator)
                token_idx = perm[:token_count]
                noise = torch.randn(
                    tensor[:, token_idx, :].shape,
                    device=tensor.device,
                    dtype=tensor.dtype,
                    generator=generator,
                )
                ref = tensor[:, :first_n, :]
                noise = noise * ref.std().clamp(min=1e-6) + ref.mean()
                tensor[:, token_idx, :] = noise
            else:
                raise AssertionError(f"Unhandled kv_intervention mode: {mode}")

    return cache, meta
