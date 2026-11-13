from __future__ import annotations

import json
import logging
import os
import time
from pathlib import Path
from typing import Any

import torch
from hydra.utils import instantiate
from omegaconf import DictConfig, ListConfig, OmegaConf
from PIL import Image
from torch.utils.data import DataLoader

from fastwam.attacks.attack_objectives import (
    fastwam_action_divergence_loss,
    fastwam_action_divergence_upa_loss,
    fastwam_action_denoising_loss,
    fastwam_position_aware_untargeted_loss,
    fastwam_target_manipulation_loss,
    fastwam_upa_feature_misalignment_loss,
    freeze_victim_model,
)
from fastwam.attacks.patch_ops import apply_patch_to_video, load_patch_tensor, save_patch_tensor
from fastwam.runtime import _mixed_precision_to_model_dtype, build_datasets
from fastwam.utils.logging_config import setup_logging
from fastwam.utils.pytorch_utils import set_global_seed


def _resolve_device(cfg: DictConfig) -> str:
    explicit = cfg.ATTACK.get("device", None)
    if explicit is not None:
        return str(explicit)
    if torch.cuda.is_available():
        return f"cuda:{int(cfg.get('gpu_id', 0))}"
    return "cpu"


def _init_patch(cfg: DictConfig, device: str) -> torch.nn.Parameter:
    patch_cfg = cfg.ATTACK.patch
    init_path = patch_cfg.get("init_path", None)
    if init_path:
        patch = load_patch_tensor(str(init_path))
    else:
        size = patch_cfg.get("size", [3, 50, 50])
        if len(size) != 3 or int(size[0]) != 3:
            raise ValueError(f"ATTACK.patch.size must be [3,H,W], got {size}.")
        init = str(patch_cfg.get("init", "random")).strip().lower()
        if init == "random":
            patch = torch.rand(int(size[0]), int(size[1]), int(size[2]), dtype=torch.float32)
        elif init == "gray":
            patch = torch.full((int(size[0]), int(size[1]), int(size[2])), 0.5, dtype=torch.float32)
        elif init == "zeros":
            patch = torch.zeros(int(size[0]), int(size[1]), int(size[2]), dtype=torch.float32)
        else:
            raise ValueError(f"Unsupported ATTACK.patch.init={init!r}; expected random, gray, or zeros.")
    return torch.nn.Parameter(patch.to(device=device, dtype=torch.float32))


def _jsonable(value: Any) -> Any:
    if torch.is_tensor(value):
        return value.detach().cpu().tolist()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    return value


def _video_frame_to_image(frame: torch.Tensor) -> Image.Image:
    arr = (
        frame.detach()
        .float()
        .clamp(-1.0, 1.0)
        .add(1.0)
        .mul(127.5)
        .round()
        .to(torch.uint8)
        .cpu()
        .permute(1, 2, 0)
        .numpy()
    )
    return Image.fromarray(arr)


def _save_sanity_images(output_dir: Path, step: int, clean_video: torch.Tensor, patched_video: torch.Tensor) -> None:
    sanity_dir = output_dir / "sanity"
    sanity_dir.mkdir(parents=True, exist_ok=True)
    clean_frame = clean_video[0, :, 0]
    patched_frame = patched_video[0, :, 0]
    diff_frame = (patched_frame.float() - clean_frame.float()).abs().clamp(0.0, 2.0) - 1.0
    _video_frame_to_image(clean_frame).save(sanity_dir / f"step{step:06d}_clean.png")
    _video_frame_to_image(patched_frame).save(sanity_dir / f"step{step:06d}_patched.png")
    _video_frame_to_image(diff_frame).save(sanity_dir / f"step{step:06d}_diff.png")


def _next_batch(data_iter, loader):
    try:
        return next(data_iter), data_iter
    except StopIteration:
        data_iter = iter(loader)
        return next(data_iter), data_iter


def _cfg_value(value: Any) -> Any:
    if isinstance(value, (DictConfig, ListConfig)):
        return OmegaConf.to_container(value, resolve=True)
    return value


def _cfg_get_nested(cfg: DictConfig, path: str, default: Any = None) -> Any:
    current: Any = cfg
    for part in path.split("."):
        if current is None:
            return default
        if isinstance(current, (DictConfig, dict)):
            current = current.get(part, default)
        else:
            return default
    return current


def _feature_target_or_default(attack_cfg: DictConfig, default: str) -> str:
    value = attack_cfg.get("feature_target", None)
    if value is None or str(value).strip() == "":
        return default
    return str(value)


def _float_or_default(attack_cfg: DictConfig, key: str, default: float) -> float:
    value = attack_cfg.get(key, None)
    if value is None or str(value).strip() == "":
        return float(default)
    return float(value)


def _sample_attack_float(attack_cfg: DictConfig, key: str, default: float) -> float:
    range_value = attack_cfg.get(f"{key}_range", None)
    if range_value is None:
        return float(attack_cfg.get(key, default))
    values = _cfg_value(range_value)
    if not isinstance(values, (list, tuple)) or len(values) != 2:
        raise ValueError(f"ATTACK.{key}_range must be [min, max], got {range_value!r}.")
    low, high = float(values[0]), float(values[1])
    if high < low:
        raise ValueError(f"ATTACK.{key}_range max must be >= min, got {range_value!r}.")
    return float(torch.empty(()).uniform_(low, high).item())


def _attack_apply_kwargs(attack_cfg: DictConfig) -> dict[str, Any]:
    location = str(attack_cfg.get("location", "roboticattack"))
    if bool(attack_cfg.get("randomize_patch", False)) and attack_cfg.get("x", None) is None and attack_cfg.get("y", None) is None:
        location = "random"
    return {
        "task_suite_name": str(attack_cfg.get("task_suite_name", "libero_10")),
        "location": location,
        "x": attack_cfg.get("x", None),
        "y": attack_cfg.get("y", None),
        "margin": int(attack_cfg.get("margin", 8)),
        "frame_mode": str(attack_cfg.get("frame_mode", "first")),
        "geometry": bool(attack_cfg.get("geometry", False)),
        "angle": _sample_attack_float(attack_cfg, "angle", 0.0),
        "shx": _sample_attack_float(attack_cfg, "shx", 0.0),
        "shy": _sample_attack_float(attack_cfg, "shy", 0.0),
        "scale": _sample_attack_float(attack_cfg, "scale", 1.0),
        "value_range": "-1_1",
    }


def _make_non_patch_sigma(
    clean_video: torch.Tensor,
    patch_mask: torch.Tensor,
    *,
    eps: float,
) -> torch.Tensor:
    sigma = torch.zeros_like(clean_video, requires_grad=True)
    sigma.data.uniform_(-float(eps), float(eps))
    sigma.data.mul_(1.0 - patch_mask)
    return sigma


def _run_rupa_inner_minimization(
    model: torch.nn.Module,
    base_sample: dict[str, Any],
    clean_video: torch.Tensor,
    patched_video: torch.Tensor,
    patch_mask: torch.Tensor,
    attack_cfg: DictConfig,
) -> tuple[torch.Tensor, dict[str, float]]:
    eps = float(_cfg_get_nested(attack_cfg, "rupa.eps", 0.0) or 0.0)
    steps = int(_cfg_get_nested(attack_cfg, "rupa.steps", 0) or 0)
    if eps <= 0.0 or steps <= 0:
        return patched_video, {}
    step_size_cfg = _cfg_get_nested(attack_cfg, "rupa.step_size", None)
    step_size = float(step_size_cfg) if step_size_cfg is not None else (2.0 * eps / max(steps, 1))
    sigma = _make_non_patch_sigma(clean_video, patch_mask, eps=eps)
    inner_metrics: dict[str, float] = {}
    for _ in range(steps):
        if sigma.grad is not None:
            sigma.grad.zero_()
        inner_video = (patched_video.detach() + sigma * (1.0 - patch_mask)).clamp(-1.0, 1.0)
        inner_sample = dict(base_sample)
        inner_sample["video"] = inner_video
        clean_sample = dict(base_sample)
        clean_sample["video"] = clean_video.detach()
        inner_score, metric_values = fastwam_upa_feature_misalignment_loss(
            model,
            clean_sample,
            inner_sample,
            feature_target=_feature_target_or_default(
                attack_cfg,
                "visual_kv"
                if str(attack_cfg.get("objective", "")).strip().lower() == "action_divergence_upa"
                else "action_tokens",
            ),
            lambda_l1=_float_or_default(attack_cfg, "lambda_l1", 0.1),
            lambda_con=_float_or_default(
                attack_cfg,
                "lambda_con",
                1.0
                if str(attack_cfg.get("objective", "")).strip().lower() == "action_divergence_upa"
                else 10.0,
            ),
            contrastive_temp=_float_or_default(attack_cfg, "contrastive_temp", 0.07),
        )
        inner_score.backward()
        if sigma.grad is None:
            break
        with torch.no_grad():
            sigma.add_(-step_size * sigma.grad.sign())
            sigma.clamp_(-eps, eps)
            sigma.mul_(1.0 - patch_mask)
        inner_metrics = {f"rupa_inner_{key}": float(value) for key, value in metric_values.items()}
        inner_metrics["rupa_inner_loss"] = float(inner_score.detach().float().item())
    final_video = (patched_video + sigma.detach() * (1.0 - patch_mask)).clamp(-1.0, 1.0)
    inner_metrics["rupa_eps"] = eps
    inner_metrics["rupa_steps"] = float(steps)
    return final_video, inner_metrics


def compute_attack_objective(
    model: torch.nn.Module,
    attack_sample: dict[str, Any],
    attack_cfg: DictConfig,
) -> tuple[torch.Tensor, float, dict[str, float], str]:
    objective = str(attack_cfg.get("objective", "action_denoising")).strip().lower()
    if objective == "action_denoising":
        objective_value, loss_metrics = fastwam_action_denoising_loss(model, attack_sample)
        attack_loss = -objective_value
        best_metric = float(objective_value.detach().float().item())
    elif objective == "target_manipulation":
        objective_value, loss_metrics = fastwam_target_manipulation_loss(
            model,
            attack_sample,
            target_action=_cfg_value(attack_cfg.get("target_action", None)),
            target_loss=str(attack_cfg.get("target_loss", "mse")),
            dim_weights=_cfg_value(attack_cfg.get("dim_weights", None)),
        )
        attack_loss = objective_value
        best_metric = -float(objective_value.detach().float().item())
    elif objective == "position_aware_untargeted":
        objective_value, loss_metrics = fastwam_position_aware_untargeted_loss(
            model,
            attack_sample,
            dim_weights=_cfg_value(attack_cfg.get("dim_weights", None)),
            delta_action_dim_mask=_cfg_value(attack_cfg.get("delta_action_dim_mask", None)),
        )
        attack_loss = -objective_value
        best_metric = float(objective_value.detach().float().item())
    elif objective == "upa_feature_misalignment":
        clean_sample = attack_sample.get("clean_sample")
        if not isinstance(clean_sample, dict):
            raise ValueError("objective=upa_feature_misalignment requires attack_sample['clean_sample'].")
        objective_value, loss_metrics = fastwam_upa_feature_misalignment_loss(
            model,
            clean_sample,
            attack_sample,
            feature_target=_feature_target_or_default(attack_cfg, "action_tokens"),
            lambda_l1=_float_or_default(attack_cfg, "lambda_l1", 0.1),
            lambda_con=_float_or_default(attack_cfg, "lambda_con", 10.0),
            contrastive_temp=_float_or_default(attack_cfg, "contrastive_temp", 0.07),
        )
        attack_loss = -objective_value
        best_metric = float(objective_value.detach().float().item())
    elif objective == "action_divergence":
        clean_sample = attack_sample.get("clean_sample")
        if not isinstance(clean_sample, dict):
            raise ValueError("objective=action_divergence requires attack_sample['clean_sample'].")
        objective_value, loss_metrics = fastwam_action_divergence_loss(
            model,
            clean_sample,
            attack_sample,
            dim_weights=_cfg_value(attack_cfg.get("dim_weights", None)),
        )
        attack_loss = -objective_value
        best_metric = float(objective_value.detach().float().item())
    elif objective == "action_divergence_upa":
        clean_sample = attack_sample.get("clean_sample")
        if not isinstance(clean_sample, dict):
            raise ValueError("objective=action_divergence_upa requires attack_sample['clean_sample'].")
        objective_value, loss_metrics = fastwam_action_divergence_upa_loss(
            model,
            clean_sample,
            attack_sample,
            feature_target=_feature_target_or_default(attack_cfg, "visual_kv"),
            lambda_action_div=_float_or_default(attack_cfg, "lambda_action_div", 1.0),
            lambda_l1=_float_or_default(attack_cfg, "lambda_l1", 0.1),
            lambda_con=_float_or_default(attack_cfg, "lambda_con", 1.0),
            contrastive_temp=_float_or_default(attack_cfg, "contrastive_temp", 0.07),
            dim_weights=_cfg_value(attack_cfg.get("dim_weights", None)),
        )
        attack_loss = -objective_value
        best_metric = float(objective_value.detach().float().item())
    else:
        raise ValueError(
            "Unsupported ATTACK.objective="
            f"{objective!r}; expected action_denoising, target_manipulation, "
            "position_aware_untargeted, upa_feature_misalignment, action_divergence, "
            "or action_divergence_upa."
        )
    loss_metrics = dict(loss_metrics)
    loss_metrics["objective_value"] = float(objective_value.detach().float().item())
    return attack_loss, best_metric, loss_metrics, objective


def run_fastwam_patch_attack(cfg: DictConfig) -> dict[str, Any]:
    setup_logging(log_level=logging.INFO)
    if cfg.get("seed", None) is not None:
        set_global_seed(int(cfg.seed), get_worker_init_fn=False)
    if cfg.get("ckpt", None) is None:
        raise ValueError("cfg.ckpt must point to a trained FastWAM checkpoint.")
    if cfg.get("max_steps", None) is None:
        raise ValueError("cfg.max_steps must be set for patch attack training.")

    output_dir = Path(os.path.expanduser(os.path.expandvars(str(cfg.output_dir))))
    output_dir.mkdir(parents=True, exist_ok=True)
    with open(output_dir / "config.yaml", "w", encoding="utf-8") as f:
        OmegaConf.save(config=cfg, f=f)

    device = _resolve_device(cfg)
    model_dtype = _mixed_precision_to_model_dtype(str(cfg.get("mixed_precision", "bf16")))
    model = instantiate(cfg.model, model_dtype=model_dtype, device=device)
    model.load_checkpoint(str(cfg.ckpt))
    model = freeze_victim_model(model.to(device))
    logging.info("Loaded frozen FastWAM victim checkpoint: %s", cfg.ckpt)

    train_ds, _ = build_datasets(cfg.data)
    num_workers = int(cfg.num_workers)
    loader_kwargs: dict[str, Any] = {}
    if num_workers > 0:
        loader_kwargs["persistent_workers"] = bool(cfg.get("persistent_workers", True))
        loader_kwargs["prefetch_factor"] = int(cfg.get("prefetch_factor", 2))
    loader = DataLoader(
        train_ds,
        batch_size=int(cfg.batch_size),
        shuffle=True,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        **loader_kwargs,
    )
    data_iter = iter(loader)

    patch = _init_patch(cfg, device)
    optimizer = torch.optim.AdamW(
        [patch],
        lr=float(cfg.learning_rate),
        weight_decay=float(cfg.get("weight_decay", 0.0)),
        betas=(0.9, 0.95),
    )
    metrics_path = output_dir / "metrics.jsonl"
    best_metric = None
    start_time = time.perf_counter()

    attack_cfg = cfg.ATTACK
    for step in range(1, int(cfg.max_steps) + 1):
        sample, data_iter = _next_batch(data_iter, loader)
        clean_video = sample["video"].to(device=device, dtype=torch.float32, non_blocking=True)
        needs_patch_mask = bool(_cfg_get_nested(attack_cfg, "rupa.enabled", False))
        patched_video, patch_event = apply_patch_to_video(
            clean_video,
            patch.clamp(0.0, 1.0),
            return_mask=needs_patch_mask,
            **_attack_apply_kwargs(attack_cfg),
        )
        rupa_metrics: dict[str, float] = {}
        if needs_patch_mask:
            patch_mask = patch_event.get("patch_mask")
            if not torch.is_tensor(patch_mask):
                raise ValueError("RUPA requires apply_patch_to_video(..., return_mask=True).")
            patched_video, rupa_metrics = _run_rupa_inner_minimization(
                model,
                sample,
                clean_video,
                patched_video,
                patch_mask,
                attack_cfg,
            )
        attack_sample = dict(sample)
        attack_sample["video"] = patched_video
        if str(attack_cfg.get("objective", "action_denoising")).strip().lower() in {
            "upa_feature_misalignment",
            "action_divergence",
            "action_divergence_upa",
        }:
            clean_sample = dict(sample)
            clean_sample["video"] = clean_video.detach()
            attack_sample["clean_sample"] = clean_sample

        attack_loss, metric_for_best, loss_metrics, objective = compute_attack_objective(
            model,
            attack_sample,
            attack_cfg,
        )
        loss_metrics.update(rupa_metrics)

        optimizer.zero_grad(set_to_none=True)
        attack_loss.backward()
        grad_norm = None if patch.grad is None else float(patch.grad.detach().float().norm().item())
        optimizer.step()
        with torch.no_grad():
            patch.clamp_(0.0, 1.0)

        if best_metric is None or metric_for_best > best_metric:
            best_metric = metric_for_best
            save_patch_tensor(output_dir / "best" / "patch.pt", patch.detach(), step=step)

        if step == 1 or (
            int(attack_cfg.get("sanity_every", 0)) > 0
            and step % int(attack_cfg.get("sanity_every", 0)) == 0
        ):
            _save_sanity_images(output_dir, step, clean_video, patched_video)

        if int(cfg.save_every) > 0 and step % int(cfg.save_every) == 0:
            save_patch_tensor(output_dir / "checkpoints" / f"step_{step:06d}.pt", patch.detach(), step=step)

        record = {
            "step": step,
            "objective": objective,
            "attack_loss": float(attack_loss.detach().float().item()),
            "best_metric": best_metric,
            "grad_norm": grad_norm,
            "patch_min": float(patch.detach().min().item()),
            "patch_max": float(patch.detach().max().item()),
            "elapsed_sec": float(time.perf_counter() - start_time),
            "patch_event": _jsonable({key: value for key, value in patch_event.items() if key != "patch_mask"}),
        }
        record.update(loss_metrics)
        with open(metrics_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=True) + "\n")

        if int(cfg.log_every) > 0 and step % int(cfg.log_every) == 0:
            logging.info(
                "[attack] step=%d/%d objective=%s objective_value=%.6f attack_loss=%.6f grad_norm=%s",
                step,
                int(cfg.max_steps),
                objective,
                float(loss_metrics["objective_value"]),
                float(attack_loss.detach().float().item()),
                "None" if grad_norm is None else f"{grad_norm:.6f}",
            )

    save_patch_tensor(output_dir / "last" / "patch.pt", patch.detach(), step=int(cfg.max_steps))
    summary = {
        "output_dir": str(output_dir),
        "last_patch": str(output_dir / "last" / "patch.pt"),
        "best_patch": str(output_dir / "best" / "patch.pt"),
        "metrics": str(metrics_path),
        "best_metric": best_metric,
        "best_action_loss": (
            best_metric
            if str(attack_cfg.get("objective", "action_denoising")).strip().lower() == "action_denoising"
            else None
        ),
    }
    with open(output_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=True, indent=2)
    logging.info("Finished FastWAM patch attack training: %s", summary)
    return summary
