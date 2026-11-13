from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch
import torch.nn.functional as F


def freeze_victim_model(model: torch.nn.Module) -> torch.nn.Module:
    model.eval()
    for param in model.parameters():
        param.requires_grad_(False)
    return model


def _encode_video_latents_with_grad(model: torch.nn.Module, video_tensor: torch.Tensor, tiled: bool = False) -> torch.Tensor:
    return model.vae.encode(
        video_tensor,
        device=model.device,
        tiled=tiled,
    )


def _build_inputs_with_grad(model: torch.nn.Module, sample: dict[str, Any], tiled: bool = False) -> dict[str, Any]:
    video = sample["video"]
    context = sample["context"]
    context_mask = sample["context_mask"]
    action = sample["action"]
    proprio = sample.get("proprio", None)
    action_is_pad = sample.get("action_is_pad", None)
    image_is_pad = sample.get("image_is_pad", None)

    if video.ndim != 5 or video.shape[1] != 3:
        raise ValueError(f"`sample['video']` must be [B,3,T,H,W], got {tuple(video.shape)}.")
    if action.ndim != 3:
        raise ValueError(f"`sample['action']` must be [B,T,D], got {tuple(action.shape)}.")
    if video.shape[2] <= 1 or video.shape[2] % 4 != 1:
        raise ValueError(f"`sample['video']` T must be >1 and satisfy T % 4 == 1, got {video.shape[2]}.")
    if action.shape[1] % (video.shape[2] - 1) != 0:
        raise ValueError(
            "`sample['action']` temporal dimension must be divisible by video transitions: "
            f"action_T={action.shape[1]} video_transitions={video.shape[2] - 1}."
        )

    input_video = video.to(device=model.device, dtype=model.torch_dtype, non_blocking=True)
    input_latents = _encode_video_latents_with_grad(model, input_video, tiled=tiled)

    first_frame_latents = None
    fuse_flag = False
    if getattr(model.video_expert, "fuse_vae_embedding_in_latents", False):
        first_frame_latents = input_latents[:, :, 0:1]
        fuse_flag = True

    if context.ndim != 3 or context_mask.ndim != 2:
        raise ValueError(
            f"`context/context_mask` must be [B,L,D]/[B,L], got {tuple(context.shape)} and {tuple(context_mask.shape)}."
        )
    context = context.to(device=model.device, dtype=model.torch_dtype, non_blocking=True)
    context_mask = context_mask.to(device=model.device, dtype=torch.bool, non_blocking=True)
    if model.proprio_encoder is not None:
        if proprio is None:
            raise ValueError("`sample['proprio']` is required when `proprio_dim` is enabled.")
        if proprio.ndim != 3:
            raise ValueError(f"`sample['proprio']` must be [B,T,D], got {tuple(proprio.shape)}.")
        proprio = proprio[:, 0, :]
        context, context_mask = model._append_proprio_to_context(
            context=context,
            context_mask=context_mask,
            proprio=proprio.to(device=model.device, dtype=model.torch_dtype),
        )

    action = action.to(device=model.device, dtype=model.torch_dtype, non_blocking=True)
    if action_is_pad is not None:
        action_is_pad = action_is_pad.to(device=model.device, dtype=torch.bool, non_blocking=True)
    if image_is_pad is not None:
        image_is_pad = image_is_pad.to(device=model.device, dtype=torch.bool, non_blocking=True)

    return {
        "context": context,
        "context_mask": context_mask,
        "input_latents": input_latents,
        "first_frame_latents": first_frame_latents,
        "fuse_vae_embedding_in_latents": fuse_flag,
        "action": action,
        "action_is_pad": action_is_pad,
        "image_is_pad": image_is_pad,
    }


def _mask_mean_per_sample(values: torch.Tensor, action_is_pad: torch.Tensor | None) -> torch.Tensor:
    if action_is_pad is None:
        return values.mean(dim=1)
    valid = (~action_is_pad).to(device=values.device, dtype=values.dtype)
    valid_sum = valid.sum(dim=1).clamp(min=1.0)
    return (values * valid).sum(dim=1) / valid_sum


def _default_dim_weights(action_dim: int, *, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    weights = torch.ones(action_dim, device=device, dtype=dtype)
    if action_dim >= 7:
        weights[3:6] = 0.5
        weights[6] = 0.1
    return weights


def _dim_weights_from_config(
    dim_weights: Any,
    action_dim: int,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    if dim_weights is None:
        weights = _default_dim_weights(action_dim, device=device, dtype=dtype)
    elif torch.is_tensor(dim_weights):
        weights = dim_weights.to(device=device, dtype=dtype)
    elif isinstance(dim_weights, Mapping) or hasattr(dim_weights, "items"):
        raw = {str(k): v for k, v in dim_weights.items()}
        if "values" in raw:
            weights = torch.as_tensor(list(raw["values"]), device=device, dtype=dtype)
        else:
            weights = torch.full(
                (action_dim,),
                float(raw.get("default", 1.0)),
                device=device,
                dtype=dtype,
            )
            groups = {
                "xyz": range(0, min(3, action_dim)),
                "position": range(0, min(3, action_dim)),
                "pos": range(0, min(3, action_dim)),
                "rot": range(3, min(6, action_dim)),
                "rotation": range(3, min(6, action_dim)),
                "gripper": [action_dim - 1] if action_dim > 0 else [],
            }
            for key, value in raw.items():
                if key in {"default", "values"}:
                    continue
                if key in groups:
                    for idx in groups[key]:
                        weights[idx] = float(value)
                elif key.isdigit():
                    idx = int(key)
                    if idx < 0 or idx >= action_dim:
                        raise ValueError(f"ATTACK.dim_weights index {idx} is outside action dim {action_dim}.")
                    weights[idx] = float(value)
                else:
                    raise ValueError(f"Unsupported ATTACK.dim_weights key {key!r}.")
    else:
        weights = torch.as_tensor(list(dim_weights), device=device, dtype=dtype)

    if weights.ndim != 1 or weights.shape[0] != action_dim:
        raise ValueError(f"ATTACK.dim_weights must have shape [{action_dim}], got {tuple(weights.shape)}.")
    if torch.isfinite(weights).logical_not().any():
        raise ValueError("ATTACK.dim_weights contains NaN or Inf values.")
    if (weights < 0).any():
        raise ValueError("ATTACK.dim_weights must be non-negative.")
    if float(weights.sum().detach().cpu().item()) <= 0.0:
        raise ValueError("ATTACK.dim_weights must contain at least one positive weight.")
    return weights


def _delta_mask_from_config(
    delta_action_dim_mask: Any,
    action_dim: int,
    *,
    device: torch.device,
) -> torch.Tensor:
    if delta_action_dim_mask is None:
        mask = torch.ones(action_dim, device=device, dtype=torch.bool)
        if action_dim >= 7:
            mask[6] = False
        return mask
    if torch.is_tensor(delta_action_dim_mask):
        mask = delta_action_dim_mask.to(device=device, dtype=torch.bool)
    else:
        mask = torch.as_tensor(list(delta_action_dim_mask), device=device, dtype=torch.bool)
    if mask.ndim != 1 or mask.shape[0] != action_dim:
        raise ValueError(
            f"ATTACK.delta_action_dim_mask must have shape [{action_dim}], got {tuple(mask.shape)}."
        )
    return mask


def _broadcast_target_action(target_action: Any, reference_action: torch.Tensor) -> torch.Tensor:
    if target_action is None:
        raise ValueError("ATTACK.target_action must be set when ATTACK.objective=target_manipulation.")
    batch, horizon, action_dim = reference_action.shape
    target = torch.as_tensor(target_action, device=reference_action.device, dtype=reference_action.dtype)
    if target.ndim == 1:
        if target.shape[0] != action_dim:
            raise ValueError(f"ATTACK.target_action must have action dim {action_dim}, got {target.shape[0]}.")
        target = target.view(1, 1, action_dim).expand(batch, horizon, action_dim)
    elif target.ndim == 2:
        if target.shape != (horizon, action_dim):
            raise ValueError(
                "ATTACK.target_action with rank 2 must have shape "
                f"[{horizon}, {action_dim}], got {tuple(target.shape)}."
            )
        target = target.unsqueeze(0).expand(batch, horizon, action_dim)
    elif target.ndim == 3:
        if target.shape[1:] != (horizon, action_dim):
            raise ValueError(
                "ATTACK.target_action with rank 3 must have trailing shape "
                f"[{horizon}, {action_dim}], got {tuple(target.shape)}."
            )
        if target.shape[0] == 1:
            target = target.expand(batch, horizon, action_dim)
        elif target.shape[0] != batch:
            raise ValueError(f"ATTACK.target_action batch dim must be 1 or {batch}, got {target.shape[0]}.")
    else:
        raise ValueError("ATTACK.target_action must be rank 1, 2, or 3.")
    return target


def _fastwam_action_forward_with_grad(
    model: torch.nn.Module,
    sample: dict[str, Any],
    *,
    tiled: bool = False,
    forward_controls: dict[str, torch.Tensor] | None = None,
    return_forward_controls: bool = False,
    collect_video_kv_cache: bool = False,
) -> dict[str, Any]:
    """Run the FastWAM action denoising path while preserving input-video gradients."""
    if str(getattr(model, "dynamics_placement", "video")).strip().lower() == "action":
        raise ValueError(
            "Gradient attack forward does not support action-side dynamics placement."
        )
    inputs = _build_inputs_with_grad(model, sample, tiled=tiled)
    input_latents = inputs["input_latents"]
    batch_size = input_latents.shape[0]
    context = inputs["context"]
    context_mask = inputs["context_mask"]
    action = inputs["action"]
    action_is_pad = inputs["action_is_pad"]

    controls = forward_controls or {}
    noise_video = controls.get("noise_video")
    if noise_video is None:
        noise_video = torch.randn_like(input_latents)
    else:
        noise_video = noise_video.to(device=input_latents.device, dtype=input_latents.dtype)
    timestep_video = controls.get("timestep_video")
    if timestep_video is None:
        timestep_video = model.train_video_scheduler.sample_training_t(
            batch_size=batch_size,
            device=model.device,
            dtype=input_latents.dtype,
        )
    else:
        timestep_video = timestep_video.to(device=model.device, dtype=input_latents.dtype)
    latents = model.train_video_scheduler.add_noise(input_latents, noise_video, timestep_video)
    if inputs["first_frame_latents"] is not None:
        latents[:, :, 0:1] = inputs["first_frame_latents"]

    noise_action = controls.get("noise_action")
    if noise_action is None:
        noise_action = torch.randn_like(action)
    else:
        noise_action = noise_action.to(device=action.device, dtype=action.dtype)
    timestep_action = controls.get("timestep_action")
    if timestep_action is None:
        timestep_action = model.train_action_scheduler.sample_training_t(
            batch_size=batch_size,
            device=model.device,
            dtype=action.dtype,
        )
    else:
        timestep_action = timestep_action.to(device=model.device, dtype=action.dtype)
    noisy_action = model.train_action_scheduler.add_noise(action, noise_action, timestep_action)
    target_action = model.train_action_scheduler.training_target(action, noise_action, timestep_action)

    video_pre = model.video_expert.pre_dit(
        x=latents,
        timestep=timestep_video,
        context=context,
        context_mask=context_mask,
        action=action,
        fuse_vae_embedding_in_latents=inputs["fuse_vae_embedding_in_latents"],
    )
    video_pre = model._augment_video_pre_with_registers(video_pre)
    action_pre = model.action_expert.pre_dit(
        action_tokens=noisy_action,
        timestep=timestep_action,
        context=context,
        context_mask=context_mask,
    )

    register_layout = model._video_register_layout(video_pre)
    if collect_video_kv_cache and register_layout is not None:
        raise ValueError("feature_target=visual_kv/video_kv currently requires model.registers.enabled=false.")
    attention_mask = model._build_mot_attention_mask(
        video_seq_len=video_pre["tokens"].shape[1],
        action_seq_len=action_pre["tokens"].shape[1],
        video_tokens_per_frame=int(video_pre["meta"]["tokens_per_frame"]),
        device=video_pre["tokens"].device,
        register_layout=register_layout,
    )
    tokens_out = model.mot(
        embeds_all={
            "video": video_pre["tokens"],
            "action": action_pre["tokens"],
        },
        attention_mask=attention_mask,
        freqs_all={
            "video": video_pre["freqs"],
            "action": action_pre["freqs"],
        },
        context_all={
            "video": {
                "context": video_pre["context"],
                "mask": video_pre["context_mask"],
            },
            "action": {
                "context": action_pre["context"],
                "mask": action_pre["context_mask"],
            },
        },
        t_mod_all={
            "video": video_pre["t_mod"],
            "action": action_pre["t_mod"],
        },
        stopgrad_video_kv_for_action=model.stopgrad_video_kv_for_action,
        collect_video_kv_cache=collect_video_kv_cache,
    )
    pred_action = model.action_expert.post_dit(tokens_out["action"], action_pre)

    sigma = (timestep_action / float(model.train_action_scheduler.num_train_timesteps)).to(
        noisy_action.device,
        dtype=noisy_action.dtype,
    )
    sigma = sigma.view(-1, *([1] * (noisy_action.ndim - 1)))
    pred_clean_action = noisy_action - sigma * pred_action

    action_weight = model.train_action_scheduler.training_weight(timestep_action).to(
        action.device,
        dtype=action.dtype,
    )
    result: dict[str, Any] = {
        "pred_action": pred_action,
        "target_action": target_action,
        "pred_clean_action": pred_clean_action,
        "clean_action": action,
        "noisy_action": noisy_action,
        "action_tokens": tokens_out["action"],
        "action_is_pad": action_is_pad,
        "action_weight": action_weight,
        "timestep_action": timestep_action,
        "video_token_layout": {
            "video_seq_len": int(video_pre["tokens"].shape[1]),
            "tokens_per_frame": int(video_pre["meta"]["tokens_per_frame"]),
        },
    }
    if collect_video_kv_cache:
        result["video_kv_cache"] = tokens_out.get("video_kv_cache")
    if return_forward_controls:
        result["forward_controls"] = {
            "noise_video": noise_video.detach(),
            "timestep_video": timestep_video.detach(),
            "noise_action": noise_action.detach(),
            "timestep_action": timestep_action.detach(),
        }
    return result


def _pool_sequence_feature(
    feature: torch.Tensor,
    action_is_pad: torch.Tensor | None,
) -> torch.Tensor:
    if feature.ndim == 2:
        return feature.float()
    if feature.ndim != 3:
        raise ValueError(f"UPA feature tensor must be rank 2 or 3, got {tuple(feature.shape)}.")
    if action_is_pad is None or action_is_pad.shape[:2] != feature.shape[:2]:
        return feature.float().mean(dim=1)
    valid = (~action_is_pad).to(device=feature.device, dtype=feature.dtype).unsqueeze(-1)
    denom = valid.sum(dim=1).clamp(min=1.0)
    return (feature * valid).sum(dim=1).float() / denom.float()


def _select_upa_feature(forward: dict[str, Any], feature_target: str) -> torch.Tensor:
    target = str(feature_target).strip().lower()
    aliases = {
        "action_tokens": "action_tokens",
        "tokens_out_action": "action_tokens",
        "pred_clean_action": "pred_clean_action",
        "clean_action_prediction": "pred_clean_action",
        "pred_action": "pred_action",
        "action_noise": "pred_action",
    }
    key = aliases.get(target)
    if key is None:
        raise ValueError(
            "ATTACK.feature_target must be one of action_tokens, pred_clean_action, or pred_action; "
            f"got {feature_target!r}."
        )
    feature = forward.get(key)
    if not torch.is_tensor(feature):
        raise ValueError(f"Requested UPA feature {key!r} was not returned by the FastWAM attack forward path.")
    return _pool_sequence_feature(feature, forward.get("action_is_pad"))


def _pool_video_kv_feature(
    video_kv_cache: Any,
    video_token_layout: dict[str, Any] | None,
) -> torch.Tensor:
    if not isinstance(video_kv_cache, list) or len(video_kv_cache) == 0:
        raise ValueError("feature_target=visual_kv/video_kv requires a non-empty video_kv_cache.")
    if video_token_layout is None:
        raise ValueError("feature_target=visual_kv/video_kv requires video_token_layout metadata.")
    first_frame_tokens = int(video_token_layout.get("tokens_per_frame", 0))
    if first_frame_tokens <= 0:
        raise ValueError(f"Invalid tokens_per_frame for visual_kv feature: {first_frame_tokens}.")

    pooled_layers = []
    expected_shape = None
    for layer_idx, layer_cache in enumerate(video_kv_cache):
        if not isinstance(layer_cache, dict) or "k" not in layer_cache or "v" not in layer_cache:
            raise ValueError(f"video_kv_cache layer {layer_idx} must contain 'k' and 'v'.")
        k = layer_cache["k"]
        v = layer_cache["v"]
        if not torch.is_tensor(k) or not torch.is_tensor(v):
            raise ValueError(f"video_kv_cache layer {layer_idx} K/V must be tensors.")
        if k.ndim != 3 or v.ndim != 3 or k.shape != v.shape:
            raise ValueError(
                f"video_kv_cache layer {layer_idx} K/V must both be [B,S,D], got {tuple(k.shape)} and {tuple(v.shape)}."
            )
        if expected_shape is None:
            expected_shape = (int(k.shape[0]), int(k.shape[2]))
        elif expected_shape != (int(k.shape[0]), int(k.shape[2])):
            raise ValueError("All video_kv_cache layers must share batch and hidden dimensions.")
        if k.shape[1] < first_frame_tokens:
            raise ValueError(
                f"video_kv_cache layer {layer_idx} shorter than first-frame tokens: "
                f"{k.shape[1]} < {first_frame_tokens}."
            )
        pooled_k = k[:, :first_frame_tokens, :].float().mean(dim=1)
        pooled_v = v[:, :first_frame_tokens, :].float().mean(dim=1)
        pooled_layers.append(torch.cat([pooled_k, pooled_v], dim=-1))

    return torch.stack(pooled_layers, dim=0).mean(dim=0)


def _select_attack_feature(forward: dict[str, Any], feature_target: str) -> torch.Tensor:
    target = str(feature_target).strip().lower()
    if target in {"visual_kv", "video_kv", "video_kv_cache"}:
        return _pool_video_kv_feature(forward.get("video_kv_cache"), forward.get("video_token_layout"))
    return _select_upa_feature(forward, feature_target)


def _repulsive_contrastive_score(
    clean_feature: torch.Tensor,
    patched_feature: torch.Tensor,
    *,
    temperature: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if clean_feature.shape != patched_feature.shape:
        raise ValueError(
            "Clean and patched UPA features must have identical shape, got "
            f"{tuple(clean_feature.shape)} and {tuple(patched_feature.shape)}."
        )
    clean_norm = F.normalize(clean_feature.detach().float(), dim=-1)
    patched_norm = F.normalize(patched_feature.float(), dim=-1)
    pair_cosine = (patched_norm * clean_norm).sum(dim=-1)
    repulsive = (1.0 - pair_cosine).mean()
    if patched_norm.shape[0] > 1:
        logits = patched_norm @ clean_norm.t() / max(float(temperature), 1e-6)
        labels = torch.arange(logits.shape[0], device=logits.device)
        repulsive = repulsive + F.cross_entropy(logits, labels)
    return repulsive, pair_cosine.mean(), pair_cosine.detach()


def fastwam_upa_feature_misalignment_loss(
    model: torch.nn.Module,
    clean_sample: dict[str, Any],
    patched_sample: dict[str, Any],
    *,
    feature_target: str = "action_tokens",
    lambda_l1: float = 0.1,
    lambda_con: float = 10.0,
    contrastive_temp: float = 0.07,
    tiled: bool = False,
) -> tuple[torch.Tensor, dict[str, float]]:
    """FastWAM-native UPA feature-space score for a new opt-in attack mode."""
    target = str(feature_target).strip().lower()
    collect_video_kv = target in {"visual_kv", "video_kv", "video_kv_cache"}
    with torch.no_grad():
        clean_kwargs = {"collect_video_kv_cache": True} if collect_video_kv else {}
        clean_forward = _fastwam_action_forward_with_grad(
            model,
            clean_sample,
            tiled=tiled,
            return_forward_controls=True,
            **clean_kwargs,
        )
        clean_feature = _select_attack_feature(clean_forward, feature_target).detach()
    patched_kwargs = {"collect_video_kv_cache": True} if collect_video_kv else {}
    patched_forward = _fastwam_action_forward_with_grad(
        model,
        patched_sample,
        tiled=tiled,
        forward_controls=clean_forward.get("forward_controls"),
        **patched_kwargs,
    )
    patched_feature = _select_attack_feature(patched_forward, feature_target)

    l1_score = (patched_feature.float() - clean_feature.float()).abs().mean()
    contrastive_score, mean_cosine, _ = _repulsive_contrastive_score(
        clean_feature,
        patched_feature,
        temperature=float(contrastive_temp),
    )
    score = float(lambda_l1) * l1_score + float(lambda_con) * contrastive_score
    metrics = {
        "upa_feature_score": float(score.detach().float().item()),
        "upa_feature_l1": float(l1_score.detach().float().item()),
        "upa_feature_contrastive": float(contrastive_score.detach().float().item()),
        "upa_feature_cosine": float(mean_cosine.detach().float().item()),
        "upa_feature_lambda_l1": float(lambda_l1),
        "upa_feature_lambda_con": float(lambda_con),
        "upa_feature_target_id": float(
            {"action_tokens": 0, "pred_clean_action": 1, "pred_action": 2}.get(
                str(feature_target).strip().lower(),
                -1,
            )
        ),
    }
    return score, metrics


def _weighted_action_divergence(
    clean_forward: dict[str, Any],
    patched_forward: dict[str, Any],
    *,
    dim_weights: Any = None,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, dict[str, float]]:
    clean_action = clean_forward["pred_clean_action"].detach().float()
    patched_action = patched_forward["pred_clean_action"].float()
    if clean_action.shape != patched_action.shape:
        raise ValueError(
            "Clean and patched pred_clean_action must have identical shape, got "
            f"{tuple(clean_action.shape)} and {tuple(patched_action.shape)}."
        )
    action_dim = patched_action.shape[-1]
    weights = _dim_weights_from_config(
        dim_weights,
        action_dim,
        device=patched_action.device,
        dtype=patched_action.dtype,
    )
    diff = patched_action - clean_action
    per_token = (diff.pow(2) * weights.view(1, 1, -1)).sum(dim=-1) / weights.sum().clamp(min=eps)
    per_sample = _mask_mean_per_sample(per_token, patched_forward.get("action_is_pad"))
    action_weight = patched_forward.get("action_weight")
    if torch.is_tensor(action_weight):
        action_weight = action_weight.to(per_sample.device, dtype=per_sample.dtype)
        score = (per_sample * action_weight).mean()
    else:
        score = per_sample.mean()
    metrics = {
        "action_divergence": float(score.detach().float().item()),
        "action_divergence_unweighted": float(per_sample.detach().float().mean().item()),
        "action_divergence_l1": float(
            _mask_mean_per_sample(diff.abs().mean(dim=-1), patched_forward.get("action_is_pad"))
            .detach()
            .float()
            .mean()
            .item()
        ),
    }
    return score, metrics


def fastwam_action_divergence_loss(
    model: torch.nn.Module,
    clean_sample: dict[str, Any],
    patched_sample: dict[str, Any],
    *,
    dim_weights: Any = None,
    tiled: bool = False,
) -> tuple[torch.Tensor, dict[str, float]]:
    with torch.no_grad():
        clean_forward = _fastwam_action_forward_with_grad(
            model,
            clean_sample,
            tiled=tiled,
            return_forward_controls=True,
        )
    patched_forward = _fastwam_action_forward_with_grad(
        model,
        patched_sample,
        tiled=tiled,
        forward_controls=clean_forward.get("forward_controls"),
    )
    return _weighted_action_divergence(clean_forward, patched_forward, dim_weights=dim_weights)


def fastwam_action_divergence_upa_loss(
    model: torch.nn.Module,
    clean_sample: dict[str, Any],
    patched_sample: dict[str, Any],
    *,
    feature_target: str = "visual_kv",
    lambda_action_div: float = 1.0,
    lambda_l1: float = 0.1,
    lambda_con: float = 1.0,
    contrastive_temp: float = 0.07,
    dim_weights: Any = None,
    tiled: bool = False,
) -> tuple[torch.Tensor, dict[str, float]]:
    target = str(feature_target).strip().lower()
    collect_video_kv = target in {"visual_kv", "video_kv", "video_kv_cache"}
    with torch.no_grad():
        clean_forward = _fastwam_action_forward_with_grad(
            model,
            clean_sample,
            tiled=tiled,
            return_forward_controls=True,
            collect_video_kv_cache=collect_video_kv,
        )
        clean_feature = _select_attack_feature(clean_forward, feature_target).detach()
    patched_forward = _fastwam_action_forward_with_grad(
        model,
        patched_sample,
        tiled=tiled,
        forward_controls=clean_forward.get("forward_controls"),
        collect_video_kv_cache=collect_video_kv,
    )
    patched_feature = _select_attack_feature(patched_forward, feature_target)

    action_div, action_metrics = _weighted_action_divergence(
        clean_forward,
        patched_forward,
        dim_weights=dim_weights,
    )
    video_kv_l1 = (patched_feature.float() - clean_feature.float()).abs().mean()
    contrastive_score, mean_cosine, _ = _repulsive_contrastive_score(
        clean_feature,
        patched_feature,
        temperature=float(contrastive_temp),
    )
    score = (
        float(lambda_action_div) * action_div
        + float(lambda_l1) * video_kv_l1
        + float(lambda_con) * contrastive_score
    )
    metrics = dict(action_metrics)
    metrics.update(
        {
            "video_kv_l1": float(video_kv_l1.detach().float().item()),
            "video_kv_contrastive": float(contrastive_score.detach().float().item()),
            "video_kv_cosine": float(mean_cosine.detach().float().item()),
            "lambda_action_div": float(lambda_action_div),
            "video_kv_lambda_l1": float(lambda_l1),
            "video_kv_lambda_con": float(lambda_con),
            "action_divergence_upa_score": float(score.detach().float().item()),
        }
    )
    return score, metrics


def fastwam_action_denoising_loss(
    model: torch.nn.Module,
    sample: dict[str, Any],
    *,
    tiled: bool = False,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Action-only FastWAM loss with gradients preserved to patched input video."""
    forward = _fastwam_action_forward_with_grad(model, sample, tiled=tiled)
    pred_action = forward["pred_action"]
    target_action = forward["target_action"]
    action_is_pad = forward["action_is_pad"]
    action_weight = forward["action_weight"]
    timestep_action = forward["timestep_action"]
    assert pred_action is not None and target_action is not None
    assert action_weight is not None and timestep_action is not None

    action_loss_token = F.mse_loss(pred_action.float(), target_action.float(), reduction="none").mean(dim=2)
    action_loss_per_sample = _mask_mean_per_sample(action_loss_token, action_is_pad)
    action_weight = action_weight.to(action_loss_per_sample.device, dtype=action_loss_per_sample.dtype)
    action_loss = (action_loss_per_sample * action_weight).mean()
    metrics = {
        "action_loss": float(action_loss.detach().float().item()),
        "action_loss_unweighted": float(action_loss_per_sample.detach().float().mean().item()),
        "timestep_action": float(timestep_action.detach().float().mean().item()),
    }
    return action_loss, metrics


def fastwam_target_manipulation_loss(
    model: torch.nn.Module,
    sample: dict[str, Any],
    *,
    target_action: Any,
    target_loss: str = "mse",
    dim_weights: Any = None,
    tiled: bool = False,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Targeted manipulation loss in FastWAM normalized action space."""
    forward = _fastwam_action_forward_with_grad(model, sample, tiled=tiled)
    pred_clean_action = forward["pred_clean_action"]
    clean_action = forward["clean_action"]
    action_is_pad = forward["action_is_pad"]
    action_weight = forward["action_weight"]
    timestep_action = forward["timestep_action"]
    assert pred_clean_action is not None and clean_action is not None
    assert action_weight is not None and timestep_action is not None

    pred_clean_action = pred_clean_action.float()
    clean_action = clean_action.float()
    target = _broadcast_target_action(target_action, clean_action).float()
    weights = _dim_weights_from_config(
        dim_weights,
        clean_action.shape[-1],
        device=clean_action.device,
        dtype=pred_clean_action.dtype,
    )
    loss_name = str(target_loss).strip().lower()
    if loss_name in {"mse", "l2"}:
        loss_by_dim = F.mse_loss(pred_clean_action, target, reduction="none")
    elif loss_name in {"huber", "smooth_l1"}:
        loss_by_dim = F.smooth_l1_loss(pred_clean_action, target, reduction="none")
    else:
        raise ValueError("ATTACK.target_loss must be 'mse' or 'huber'.")

    token_loss = (loss_by_dim * weights.view(1, 1, -1)).sum(dim=-1) / weights.sum().clamp(min=1e-6)
    loss_per_sample = _mask_mean_per_sample(token_loss, action_is_pad)
    action_weight = action_weight.to(loss_per_sample.device, dtype=loss_per_sample.dtype)
    loss = (loss_per_sample * action_weight).mean()
    target_l1_token = (pred_clean_action - target).abs().mean(dim=-1)
    metrics = {
        "target_loss": float(loss.detach().float().item()),
        "target_loss_unweighted": float(loss_per_sample.detach().float().mean().item()),
        "target_action_l1": float(
            _mask_mean_per_sample(target_l1_token, action_is_pad).detach().float().mean().item()
        ),
        "timestep_action": float(timestep_action.detach().float().mean().item()),
    }
    return loss, metrics


def fastwam_position_aware_untargeted_loss(
    model: torch.nn.Module,
    sample: dict[str, Any],
    *,
    dim_weights: Any = None,
    delta_action_dim_mask: Any = None,
    tiled: bool = False,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Untargeted position-aware score that encourages action drift from clean actions."""
    forward = _fastwam_action_forward_with_grad(model, sample, tiled=tiled)
    pred_clean_action = forward["pred_clean_action"]
    clean_action = forward["clean_action"]
    action_is_pad = forward["action_is_pad"]
    action_weight = forward["action_weight"]
    timestep_action = forward["timestep_action"]
    assert pred_clean_action is not None and clean_action is not None
    assert action_weight is not None and timestep_action is not None

    pred_clean_action = pred_clean_action.float()
    clean_action = clean_action.float()
    action_dim = clean_action.shape[-1]
    weights = _dim_weights_from_config(
        dim_weights,
        action_dim,
        device=clean_action.device,
        dtype=pred_clean_action.dtype,
    )
    delta_mask = _delta_mask_from_config(delta_action_dim_mask, action_dim, device=clean_action.device)
    diff = pred_clean_action - clean_action

    distance_sq = (diff.pow(2) * weights.view(1, 1, -1)).sum(dim=-1) / weights.sum().clamp(min=eps)
    distance = torch.sqrt(distance_sq.clamp(min=0.0) + eps)

    direction_weights = weights * delta_mask.to(dtype=weights.dtype)
    if float(direction_weights.sum().detach().cpu().item()) <= 0.0:
        reverse_direction = torch.zeros_like(distance)
    else:
        pred_direction = pred_clean_action * direction_weights.view(1, 1, -1)
        clean_direction = clean_action * direction_weights.view(1, 1, -1)
        cosine = F.cosine_similarity(pred_direction, clean_direction, dim=-1, eps=eps)
        pred_norm = pred_direction.norm(dim=-1)
        clean_norm = clean_direction.norm(dim=-1)
        direction_valid = ((pred_norm > eps) & (clean_norm > eps)).to(dtype=distance.dtype)
        reverse_direction = (1.0 - cosine) * 0.5 * direction_valid

    score_token = distance + reverse_direction
    score_per_sample = _mask_mean_per_sample(score_token, action_is_pad)
    action_weight = action_weight.to(score_per_sample.device, dtype=score_per_sample.dtype)
    score = (score_per_sample * action_weight).mean()
    metrics = {
        "upa_score": float(score.detach().float().item()),
        "upa_score_unweighted": float(score_per_sample.detach().float().mean().item()),
        "upa_distance": float(_mask_mean_per_sample(distance, action_is_pad).detach().float().mean().item()),
        "upa_reverse_direction": float(
            _mask_mean_per_sample(reverse_direction, action_is_pad).detach().float().mean().item()
        ),
        "upa_delta_dims": float(delta_mask.to(dtype=torch.float32).sum().detach().cpu().item()),
        "timestep_action": float(timestep_action.detach().float().mean().item()),
    }
    return score, metrics
