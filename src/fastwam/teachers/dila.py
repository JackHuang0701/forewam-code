from __future__ import annotations

import importlib
import math
import sys
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from omegaconf import DictConfig, OmegaConf


def _parse_dtype(value: Any) -> torch.dtype:
    if isinstance(value, torch.dtype):
        return value
    key = str(value).strip().lower()
    mapping = {
        "bf16": torch.bfloat16,
        "bfloat16": torch.bfloat16,
        "torch.bfloat16": torch.bfloat16,
        "fp16": torch.float16,
        "float16": torch.float16,
        "torch.float16": torch.float16,
        "fp32": torch.float32,
        "float32": torch.float32,
        "torch.float32": torch.float32,
    }
    if key not in mapping:
        raise ValueError(
            f"Unsupported `model.dila_distill.teacher_dtype`: {value!r}. "
            "Expected one of: bf16, fp16, fp32."
        )
    return mapping[key]


def _resolve_path(value: Any, root: Path, name: str) -> Path:
    if value is None or str(value).strip() == "":
        raise ValueError(f"DiLA distillation requires `model.dila_distill.{name}`.")
    path = Path(str(value)).expanduser()
    if not path.is_absolute():
        path = root / path
    path = path.resolve()
    if not path.exists():
        raise FileNotFoundError(f"DiLA {name} not found: {path}")
    return path


def _resolve_asset_reference(value: Any, root: Path) -> str:
    """Resolve local DiLA assets while leaving Hugging Face IDs unchanged."""
    reference = str(value)
    path = Path(reference).expanduser()
    if path.is_absolute() and path.exists():
        return str(path)
    local_path = (root / path).resolve()
    if local_path.exists():
        return str(local_path)

    # The DiLA README downloads Hugging Face assets into ``./pretrained``.
    # Resolve a matching snapshot there before falling back to the HF ID.
    if "/" in reference and not path.is_absolute():
        cache_dir = root / "pretrained" / f"models--{reference.replace('/', '--')}" / "snapshots"
        if cache_dir.is_dir():
            snapshots = sorted(child for child in cache_dir.iterdir() if child.is_dir())
            if snapshots:
                return str(snapshots[0])
    return reference


def _resolve_rae_stats_path(value: Any, root: Path) -> Path:
    """Resolve configured RAE stats and the path documented by the DiLA repo."""
    candidates = []
    if value is not None and str(value).strip() != "":
        configured = Path(str(value)).expanduser()
        candidates.append(configured if configured.is_absolute() else root / configured)
    candidates.extend(
        [
            root / "pretrained" / "stats" / "dinov2" / "wReg_base" / "imagenet1k" / "stat.pt",
            root / "pretrained" / "rae" / "dinov2_stats.pt",
        ]
    )
    for candidate in candidates:
        candidate = candidate.resolve()
        if candidate.is_file():
            return candidate
    formatted = ", ".join(str(candidate.resolve()) for candidate in candidates)
    raise FileNotFoundError(
        "DiLA RAE normalization stats not found. Checked: " + formatted
    )


def _load_dila_config(config_path: Path, root: Path) -> DictConfig:
    cfg = OmegaConf.load(config_path)
    defaults = list(cfg.get("defaults", []))
    for item in defaults:
        if not isinstance(item, (dict, DictConfig)):
            continue
        for group, name in dict(item).items():
            if group == "_self_" or name is None:
                continue
            group_path = root / "configs" / str(group) / f"{name}.yaml"
            if not group_path.is_file():
                raise FileNotFoundError(
                    f"DiLA config group `{group}: {name}` not found: {group_path}"
                )
            cfg[group] = OmegaConf.load(group_path)
    OmegaConf.resolve(cfg)
    for key in ("RAE", "structure_encoder", "content_fusion", "world_model"):
        if cfg.get(key, None) is None:
            raise ValueError(f"DiLA config is missing required section `{key}`: {config_path}")
    return cfg


def _component_kwargs(cfg: DictConfig) -> dict[str, Any]:
    values = OmegaConf.to_container(cfg, resolve=True)
    if not isinstance(values, dict):
        raise TypeError(f"Expected a mapping DiLA component config, got {type(values)}")
    values.pop("_target_", None)
    return values


def _load_external_dila_modules(root: Path):
    root_str = str(root)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)
    try:
        model_module = importlib.import_module("models.model")
        encoder_module = importlib.import_module("models.RAE.encoders")
    except ImportError as exc:
        raise ImportError(
            f"Cannot import DiLA from {root}. Install the dependencies declared by the DiLA repository."
        ) from exc

    model_file = Path(getattr(model_module, "__file__", "")).resolve()
    if root not in model_file.parents:
        raise ImportError(
            "The top-level `models` package is already provided by a different repository: "
            f"{model_file}. Start FastWAM with the DiLA root first on PYTHONPATH."
        )
    return model_module, encoder_module


class _DiLARAEEncoder(nn.Module):
    """Inference-only subset of the author's RAE encode path."""

    def __init__(self, cfg: DictConfig, root: Path, encoder_module, dtype: torch.dtype):
        super().__init__()
        encoder_name = str(cfg.encoder_cls)
        if encoder_name not in encoder_module.ARCHS:
            raise ValueError(
                f"Unknown DiLA RAE encoder `{encoder_name}`; available: {sorted(encoder_module.ARCHS)}"
            )
        encoder_params = OmegaConf.to_container(cfg.encoder_params, resolve=True)
        if not isinstance(encoder_params, dict):
            raise TypeError("`DiLA RAE.encoder_params` must resolve to a mapping.")
        if "dinov2_path" in encoder_params:
            encoder_params["dinov2_path"] = _resolve_asset_reference(
                encoder_params["dinov2_path"], root
            )
        self.encoder = encoder_module.ARCHS[encoder_name](**encoder_params)
        self.input_size = int(cfg.encoder_input_size)
        self.dtype = dtype

        try:
            from transformers import AutoImageProcessor

            processor = AutoImageProcessor.from_pretrained(
                _resolve_asset_reference(cfg.encoder_config_path, root),
                use_fast=True,
            )
        except Exception as exc:
            raise RuntimeError(
                "Failed to load the DiLA RAE image processor/DINOv2 asset from "
                f"{cfg.encoder_config_path!s}."
            ) from exc
        self.register_buffer(
            "image_mean",
            torch.tensor(processor.image_mean, dtype=torch.float32).view(1, 3, 1, 1),
            persistent=False,
        )
        self.register_buffer(
            "image_std",
            torch.tensor(processor.image_std, dtype=torch.float32).view(1, 3, 1, 1),
            persistent=False,
        )

        stats_path = _resolve_rae_stats_path(cfg.get("normalization_stat_path", None), root)
        stats = torch.load(stats_path, map_location="cpu")
        if not isinstance(stats, dict) or "var" not in stats:
            raise ValueError(f"DiLA RAE normalization stats must contain `var`: {stats_path}")
        latent_var = torch.as_tensor(stats["var"], dtype=torch.float32)
        if latent_var.numel() == 0:
            raise ValueError(f"DiLA RAE normalization variance is empty: {stats_path}")
        # RAE-collections stores a null mean for DINOv2 features; the author's
        # RAE implementation treats that as zero during normalization.
        raw_mean = stats.get("mean", None)
        latent_mean = (
            torch.zeros_like(latent_var)
            if raw_mean is None
            else torch.as_tensor(raw_mean, dtype=torch.float32)
        )
        self.register_buffer("latent_mean", latent_mean)
        self.register_buffer("latent_var", latent_var)
        self.eps = float(cfg.get("eps", 1e-5))

    def train(self, mode: bool = True):
        super().train(False)
        return self

    def encode(self, video: torch.Tensor) -> torch.Tensor:
        if video.ndim != 5 or int(video.shape[1]) != 3:
            raise ValueError(
                "DiLA teacher video must have shape [B,3,T,H,W], "
                f"got {tuple(video.shape)}."
            )
        batch_size, _, num_frames, _, _ = video.shape
        frames = video.permute(0, 2, 1, 3, 4).reshape(-1, 3, video.shape[3], video.shape[4])
        frames = frames.float().mul(0.5).add(0.5).clamp(0.0, 1.0)
        if tuple(frames.shape[-2:]) != (self.input_size, self.input_size):
            frames = nn.functional.interpolate(
                frames,
                size=(self.input_size, self.input_size),
                mode="bicubic",
                align_corners=False,
            )
        frames = (frames - self.image_mean) / self.image_std
        patches = self.encoder(frames.to(dtype=self.dtype))
        if patches.ndim != 3:
            raise ValueError(f"DiLA DINOv2 encoder must return [BT,N,C], got {tuple(patches.shape)}.")
        side = math.isqrt(int(patches.shape[1]))
        if side * side != int(patches.shape[1]):
            raise ValueError(f"DiLA DINOv2 patch count must be square, got N={patches.shape[1]}.")
        encoded = patches.transpose(1, 2).reshape(batch_size, num_frames, patches.shape[2], side, side)
        latent_mean = self.latent_mean.to(device=encoded.device, dtype=encoded.dtype)
        latent_var = self.latent_var.to(device=encoded.device, dtype=encoded.dtype)
        if latent_mean.ndim == 1:
            latent_mean = latent_mean.view(1, 1, -1, 1, 1)
        elif latent_mean.ndim == 2 and int(latent_mean.shape[-1]) == int(encoded.shape[2]):
            latent_mean = latent_mean.reshape(1, 1, -1, 1, 1)
        if latent_var.ndim == 1:
            latent_var = latent_var.view(1, 1, -1, 1, 1)
        elif latent_var.ndim == 2 and int(latent_var.shape[-1]) == int(encoded.shape[2]):
            latent_var = latent_var.reshape(1, 1, -1, 1, 1)
        return (encoded - latent_mean) / torch.sqrt(latent_var + self.eps)


class DiLATeacherAdapter(nn.Module):
    """Frozen online adapter for DiLA continuous latent actions."""

    def __init__(
        self,
        *,
        dila_root: str,
        dila_ckpt_path: str,
        dila_config_path: str = "configs/train_model.yaml",
        teacher_dtype: Any = "fp32",
        output_dim: int = 256,
        device: str | torch.device = "cpu",
    ):
        super().__init__()
        self.root = _resolve_path(dila_root, Path.cwd(), "dila_root")
        if not self.root.is_dir():
            raise NotADirectoryError(f"DiLA root is not a directory: {self.root}")
        config_path = _resolve_path(dila_config_path, self.root, "dila_config_path")
        checkpoint_path = _resolve_path(dila_ckpt_path, self.root, "dila_ckpt_path")
        self.dtype = _parse_dtype(teacher_dtype)
        self.output_dim = int(output_dim)
        if self.output_dim <= 0:
            raise ValueError(f"DiLA output dimension must be positive, got {self.output_dim}.")

        cfg = _load_dila_config(config_path, self.root)
        model_module, encoder_module = _load_external_dila_modules(self.root)
        structure_encoder = model_module.STTransformer(**_component_kwargs(cfg.structure_encoder))
        content_fusion = model_module.Separate_Fusion(**_component_kwargs(cfg.content_fusion))
        world_kwargs = _component_kwargs(cfg.world_model)
        configured_dim = int(world_kwargs.get("Action_dim", -1))
        if configured_dim != self.output_dim:
            raise ValueError(
                f"DiLA Action_dim mismatch: config has {configured_dim}, expected {self.output_dim}."
            )
        self.model = model_module.Inverse_World_model(
            structure_encoder=structure_encoder,
            content_fusion=content_fusion,
            **world_kwargs,
        )
        self.rae = _DiLARAEEncoder(cfg.RAE, self.root, encoder_module, self.dtype)
        configured_embedding_dim = int(cfg.structure_encoder.Embedding_dim)
        rae_encoder = getattr(self.rae, "encoder", None)
        encoder_hidden_dim = int(getattr(rae_encoder, "hidden_size", configured_embedding_dim))
        rae_input_size = int(getattr(self.rae, "input_size", cfg.RAE.get("encoder_input_size", 224)))
        encoder_patch_size = int(getattr(rae_encoder, "patch_size", rae_input_size // int(cfg.structure_encoder.H)))
        expected_grid = int(cfg.structure_encoder.H), int(cfg.structure_encoder.W)
        if encoder_hidden_dim != configured_embedding_dim:
            raise ValueError(
                "DiLA RAE/structure embedding mismatch: "
                f"encoder={encoder_hidden_dim}, structure={configured_embedding_dim}."
            )
        if encoder_patch_size <= 0 or (
            rae_input_size // encoder_patch_size,
            rae_input_size // encoder_patch_size,
        ) != expected_grid:
            raise ValueError(
                "DiLA RAE patch grid mismatch: "
                f"input={self.rae.input_size}, patch={encoder_patch_size}, expected_grid={expected_grid}."
            )

        payload = torch.load(checkpoint_path, map_location="cpu")
        if isinstance(payload, dict) and "model" in payload:
            state_dict = payload["model"]
        elif isinstance(payload, dict) and "module" in payload:
            state_dict = payload["module"]
        else:
            state_dict = payload
        if not isinstance(state_dict, dict):
            raise ValueError(f"Unsupported DiLA checkpoint payload in {checkpoint_path}: {type(payload)}")
        if state_dict and all(str(key).startswith("module.") for key in state_dict):
            state_dict = {str(key)[7:]: value for key, value in state_dict.items()}
        self.model.load_state_dict(state_dict, strict=True)

        self.to(device=torch.device(device), dtype=self.dtype)
        self.requires_grad_(False)
        self.eval()

    def train(self, mode: bool = True):
        super().train(False)
        self.model.eval()
        self.rae.eval()
        return self

    @torch.no_grad()
    def forward(self, video: torch.Tensor) -> torch.Tensor:
        encoded = self.rae.encode(video.to(device=next(self.model.parameters()).device))
        latent_actions = self.model.get_latent_actions(encoded)
        expected = (int(video.shape[0]), int(video.shape[2]) - 1, self.output_dim)
        if tuple(latent_actions.shape) != expected:
            raise ValueError(
                f"DiLA latent action shape mismatch: got {tuple(latent_actions.shape)}, expected {expected}."
            )
        return latent_actions.detach()
