from __future__ import annotations

import hashlib
import importlib
import json
import os
import sys
from pathlib import Path
from typing import Any, Callable, Mapping, Optional

import torch
import torch.nn as nn


CDLAM_CACHE_SCHEMA_VERSION = 1
CDLAM_SAMPLE_INDICES = tuple(range(0, 33, 4))
CDLAM_PREPROCESSING_CONTRACT = (
    "raw-rgb-uint8:TCHW|center-crop:4:3|resize:480x640:bilinear-uint8|"
    "resize:240x320:bilinear-uint8|sample-indices:0,4,8,12,16,20,24,28,32"
)
CDLAM_PREPROCESSING_DIGEST = hashlib.sha256(
    CDLAM_PREPROCESSING_CONTRACT.encode("ascii")
).hexdigest()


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
            f"Unsupported `model.cdlam_distill.teacher_dtype`: {value!r}. "
            "Expected one of: bf16, fp16, fp32."
        )
    return mapping[key]


def official_cdlam_video_from_raw(raw_video: torch.Tensor) -> torch.Tensor:
    """Apply the released CD-LAM uint8 crop/resize contract to [T,3,H,W]."""
    if raw_video.ndim != 4 or int(raw_video.shape[1]) != 3:
        raise ValueError(
            "CD-LAM raw main-camera video must have shape [T,3,H,W], "
            f"got {tuple(raw_video.shape)}."
        )
    if raw_video.dtype != torch.uint8:
        raise TypeError(
            "CD-LAM raw main-camera video must be uint8 before preprocessing, "
            f"got {raw_video.dtype}."
        )

    height, width = int(raw_video.shape[2]), int(raw_video.shape[3])
    if width * 3 > height * 4:
        crop_height = height
        crop_width = int(height * (4.0 / 3.0))
    elif width * 3 < height * 4:
        crop_height = int(width / (4.0 / 3.0))
        crop_width = width
    else:
        crop_height, crop_width = height, width
    top = (height - crop_height) // 2
    left = (width - crop_width) // 2
    video = raw_video[:, :, top : top + crop_height, left : left + crop_width]
    video = torch.nn.functional.interpolate(
        video,
        size=(480, 640),
        mode="bilinear",
        align_corners=False,
    )
    video = torch.nn.functional.interpolate(
        video,
        size=(240, 320),
        mode="bilinear",
        align_corners=False,
    )
    return video.contiguous()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _manifest_latent_dim(entry: Mapping[str, Any]) -> int:
    if entry.get("latent_dim") is not None:
        return int(entry["latent_dim"])
    tensors = entry.get("tensors", {})
    for key in ("model.lam.fc.bias", "lam.fc.bias", "fc.bias"):
        shape = tensors.get(key, {}).get("shape")
        if shape and len(shape) == 1 and int(shape[0]) % 2 == 0:
            return int(shape[0]) // 2
    raise ValueError("CD-LAM manifest does not prove the Stage-1 latent dimension.")


def resolve_stage1_manifest(
    stage1_checkpoint: str | Path,
    explicit_manifest: Optional[str | Path] = None,
    *,
    max_parent_levels: int = 4,
) -> tuple[Path, dict[str, Any]]:
    stage1_path = Path(stage1_checkpoint).expanduser().resolve()
    if not stage1_path.is_file():
        raise FileNotFoundError(f"CD-LAM Stage-1 checkpoint not found: {stage1_path}")

    if explicit_manifest is not None and str(explicit_manifest).strip():
        manifest_path = Path(explicit_manifest).expanduser()
        if not manifest_path.is_absolute():
            raise ValueError("`CDLAM_ASSET_MANIFEST` must be an absolute path.")
        candidates = [manifest_path.resolve()]
    else:
        candidates = []
        current = stage1_path.parent
        for _ in range(int(max_parent_levels) + 1):
            candidate = current / "asset_manifest.json"
            if candidate.is_file():
                candidates.append(candidate.resolve())
            current = current.parent

    matches: list[tuple[Path, dict[str, Any]]] = []
    for manifest_path in candidates:
        if not manifest_path.is_file():
            raise FileNotFoundError(f"CD-LAM asset manifest not found: {manifest_path}")
        with manifest_path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        for entry in payload.get("assets", []):
            relative_path = entry.get("path")
            if not relative_path:
                continue
            resolved_entry = (manifest_path.parent / str(relative_path)).resolve()
            if resolved_entry == stage1_path:
                matches.append((manifest_path, dict(entry)))

    if len(matches) != 1:
        raise ValueError(
            "Expected exactly one CD-LAM manifest entry resolving to the Stage-1 "
            f"checkpoint, found {len(matches)} for {stage1_path}."
        )
    return matches[0]


def validate_stage1_manifest(
    stage1_checkpoint: str | Path,
    explicit_manifest: Optional[str | Path] = None,
    *,
    verify_sha256: bool = True,
) -> dict[str, Any]:
    stage1_path = Path(stage1_checkpoint).expanduser().resolve()
    manifest_path, entry = resolve_stage1_manifest(stage1_path, explicit_manifest)
    if entry.get("checkpoint_format") != "cdlam.stage1.inference":
        raise ValueError(
            "CD-LAM Stage-1 manifest checkpoint_format must be "
            f"'cdlam.stage1.inference', got {entry.get('checkpoint_format')!r}."
        )
    release_sha = str(entry.get("release_sha256", "")).strip().lower()
    if len(release_sha) != 64:
        raise ValueError("CD-LAM Stage-1 manifest has no valid release SHA-256.")
    if _manifest_latent_dim(entry) != 32:
        raise ValueError("CD-LAM Stage-1 manifest latent dimension must be 32.")
    if verify_sha256:
        actual_sha = _sha256_file(stage1_path)
        if actual_sha != release_sha:
            raise ValueError(
                "CD-LAM Stage-1 SHA-256 mismatch: "
                f"manifest={release_sha}, actual={actual_sha}."
            )
    return {
        "manifest_path": manifest_path,
        "manifest_entry": entry,
        "release_sha256": release_sha,
        "latent_dim": 32,
    }


def _extract_stage1_state(payload: Any) -> dict[str, torch.Tensor]:
    if not isinstance(payload, dict):
        raise ValueError(f"Unsupported CD-LAM Stage-1 checkpoint payload: {type(payload)}")
    # The compact release stores inference weights under ``model``; training
    # checkpoints may use ``state_dict`` or expose the tensors at the top level.
    if isinstance(payload.get("model"), dict):
        state = payload["model"]
    else:
        state = payload.get("state_dict", payload)
    if not isinstance(state, dict) or not state:
        raise ValueError("CD-LAM Stage-1 checkpoint contains no state_dict tensors.")
    tensor_state = {str(key): value for key, value in state.items() if torch.is_tensor(value)}
    if not tensor_state:
        raise ValueError("CD-LAM Stage-1 checkpoint contains no tensor weights.")
    nonfinite = [key for key, value in tensor_state.items() if not torch.isfinite(value).all()]
    if nonfinite:
        raise ValueError(f"CD-LAM Stage-1 checkpoint contains NaN/Inf tensors: {nonfinite[:5]}")
    return tensor_state


def _strip_prefix(state: Mapping[str, torch.Tensor], prefix: str) -> dict[str, torch.Tensor]:
    return {
        (key[len(prefix) :] if key.startswith(prefix) else key): value
        for key, value in state.items()
    }


def _select_stage1_state_for_model(
    state: Mapping[str, torch.Tensor], model: nn.Module
) -> tuple[dict[str, torch.Tensor], set[str], set[str]]:
    # These are the two cleanup attempts made by the released loader.
    cleaned = _strip_prefix(state, "module.")
    cleaned = _strip_prefix(cleaned, "encoder.")
    candidates = [cleaned, _strip_prefix(cleaned, "lam.")]
    model_state = model.state_dict()
    ranked = []
    for candidate in candidates:
        matched = {
            key
            for key, value in candidate.items()
            if key in model_state and tuple(value.shape) == tuple(model_state[key].shape)
        }
        unexpected = set(candidate) - set(model_state)
        ranked.append((len(matched), -len(unexpected), candidate, matched, unexpected))
    _, _, selected, matched, unexpected = max(ranked, key=lambda item: (item[0], item[1]))
    return selected, matched, unexpected


def load_verified_stage1_weights(model: nn.Module, checkpoint_path: str | Path) -> dict[str, Any]:
    payload = torch.load(Path(checkpoint_path), map_location="cpu", weights_only=False)
    state = _extract_stage1_state(payload)
    selected, matched, unexpected = _select_stage1_state_for_model(state, model)
    model_keys = set(model.state_dict())
    missing = model_keys - matched
    coverage = len(matched) / max(len(model_keys), 1)

    critical_groups = {
        "fc": lambda key: key.endswith("fc.weight") or key.endswith("fc.bias"),
        "encoder_blocks": lambda key: "encoder.transformer_blocks." in key,
        "encoder_io": lambda key: "encoder.ffn." in key or "encoder.out." in key,
        "action_prompt": lambda key: key.endswith("action_prompt"),
    }
    absent_critical = [
        name for name, predicate in critical_groups.items() if not any(predicate(key) for key in matched)
    ]
    allowed_unexpected = {key for key in unexpected if key.startswith("centerer.")}
    real_unexpected = unexpected - allowed_unexpected
    if coverage < 0.95 or len(missing) > max(8, int(0.02 * len(model_keys))):
        raise ValueError(
            "CD-LAM Stage-1 coverage is insufficient: "
            f"coverage={coverage:.3f}, missing={len(missing)}, unexpected={len(real_unexpected)}."
        )
    if real_unexpected:
        raise ValueError(
            "CD-LAM Stage-1 has unexpected model tensors after prefix cleanup: "
            f"{sorted(real_unexpected)[:8]}"
        )
    if absent_critical:
        raise ValueError(
            "CD-LAM Stage-1 did not cover critical teacher tensors: "
            f"{absent_critical}."
        )
    incompatible = model.load_state_dict(selected, strict=False)
    if set(incompatible.missing_keys) != missing or set(incompatible.unexpected_keys) != unexpected:
        raise RuntimeError("CD-LAM Stage-1 coverage accounting disagrees with load_state_dict().")
    nonfinite_model = [
        key for key, value in model.state_dict().items()
        if torch.is_tensor(value) and not torch.isfinite(value).all()
    ]
    if nonfinite_model:
        raise ValueError(
            "CD-LAM teacher contains NaN/Inf after Stage-1 loading: "
            f"{nonfinite_model[:5]}"
        )
    return {
        "coverage": coverage,
        "missing_keys": sorted(missing),
        "unexpected_keys": sorted(unexpected),
        "matched_keys": sorted(matched),
    }


def _canonical_json_value(value: Any) -> Any:
    if torch.is_tensor(value):
        if value.numel() != 1:
            return [_canonical_json_value(item) for item in value.detach().cpu().tolist()]
        return value.detach().cpu().item()
    if isinstance(value, Path):
        return str(value.expanduser().resolve())
    if isinstance(value, Mapping):
        return {str(key): _canonical_json_value(value[key]) for key in sorted(value)}
    if isinstance(value, (list, tuple)):
        return [_canonical_json_value(item) for item in value]
    return value


def canonical_sample_identity(
    *,
    dataset_identity: Any,
    dataset_index: Any,
    sample_idx: Any,
    episode_index: Any,
    frame_index: Any,
    global_sample_stride: int,
    action_video_freq_ratio: int,
    stage1_sha256: str,
    preprocessing_digest: str = CDLAM_PREPROCESSING_DIGEST,
) -> dict[str, Any]:
    identity = {
        "cache_schema_version": CDLAM_CACHE_SCHEMA_VERSION,
        "dataset_identity": dataset_identity,
        "dataset_index": dataset_index,
        "sample_idx": sample_idx,
        "episode_index": episode_index,
        "frame_index": frame_index,
        "global_sample_stride": int(global_sample_stride),
        "action_video_freq_ratio": int(action_video_freq_ratio),
        "sample_indices": list(CDLAM_SAMPLE_INDICES),
        "stage1_release_sha256": str(stage1_sha256).lower(),
        "preprocessing_digest": str(preprocessing_digest),
        "teacher_target": "z_mu",
    }
    return _canonical_json_value(identity)


def cdlam_cache_key(identity: Mapping[str, Any]) -> str:
    canonical = json.dumps(
        _canonical_json_value(identity), sort_keys=True, separators=(",", ":"), ensure_ascii=True
    )
    return hashlib.sha256(canonical.encode("ascii")).hexdigest()


def save_cdlam_cache(
    cache_root: str | Path,
    identity: Mapping[str, Any],
    z_mu: torch.Tensor,
) -> Path:
    target = torch.as_tensor(z_mu, dtype=torch.float32).detach().cpu()
    if tuple(target.shape) != (8, 32):
        raise ValueError(f"CD-LAM cache z_mu must be [8,32], got {tuple(target.shape)}.")
    if not torch.isfinite(target).all():
        raise ValueError("CD-LAM cache z_mu contains NaN/Inf.")
    metadata = _canonical_json_value(identity)
    key = cdlam_cache_key(metadata)
    root = Path(cache_root).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    path = root / f"{key}.pt"
    torch.save({"z_mu": target, "metadata": metadata, "cache_key": key}, path)
    return path


def load_cdlam_cache(
    cache_root: str | Path,
    expected_identity: Mapping[str, Any],
) -> torch.Tensor:
    expected = _canonical_json_value(expected_identity)
    key = cdlam_cache_key(expected)
    path = Path(cache_root).expanduser().resolve() / f"{key}.pt"
    if not path.is_file():
        raise FileNotFoundError(f"Missing CD-LAM z_mu cache for identity {key}: {path}")
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict):
        raise ValueError(f"CD-LAM cache payload must be a mapping: {path}")
    if payload.get("cache_key") != key or _canonical_json_value(payload.get("metadata")) != expected:
        raise ValueError(f"CD-LAM cache metadata identity mismatch: {path}")
    target = torch.as_tensor(payload.get("z_mu"), dtype=torch.float32)
    if tuple(target.shape) != (8, 32):
        raise ValueError(f"CD-LAM cache z_mu must be [8,32], got {tuple(target.shape)}: {path}")
    if not torch.isfinite(target).all():
        raise ValueError(f"CD-LAM cache z_mu contains NaN/Inf: {path}")
    return target


def _default_runtime_loader(
    *,
    acwm_root: Path,
    base_checkpoint: Optional[Path],
    stage1_checkpoint: Path,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[nn.Module, Callable[..., Mapping[str, torch.Tensor]]]:
    root_text = str(acwm_root)
    if root_text not in sys.path:
        sys.path.insert(0, root_text)
    if base_checkpoint is None:
        os.environ.pop("LAM_400K_LOCAL", None)
        os.environ.pop("CDLAM_LAM_BASE_CKPT", None)
    else:
        os.environ["LAM_400K_LOCAL"] = str(base_checkpoint)
        os.environ["CDLAM_LAM_BASE_CKPT"] = str(base_checkpoint)
    os.environ["CDLAM_STAGE1_LAM"] = str(stage1_checkpoint)

    try:
        loader = importlib.import_module("cdlam_integration.lam.model_loader")
        model_ops = importlib.import_module("cdlam_integration.lam.model_ops")
        loader._patch_sdpa()
        lam_module = importlib.import_module("external.lam.model")
    except ImportError as exc:
        raise ImportError(
            "Cannot import the pinned CD-LAM/ACWM runtime. Set `CDLAM_ACWM_ROOT` "
            "to the patched ACWM runtime containing `cdlam_integration` and `external.lam`."
        ) from exc

    model = lam_module.LAM(
        image_channels=3,
        lam_model_dim=1024,
        lam_latent_dim=32,
        lam_patch_size=16,
        lam_enc_blocks=24,
        lam_dec_blocks=24,
        lam_num_heads=16,
        ckpt_path=None if base_checkpoint is None else str(base_checkpoint),
    )
    load_verified_stage1_weights(model, stage1_checkpoint)
    model = model.to(device=device, dtype=dtype).eval()
    model.requires_grad_(False)
    inner = getattr(model, "lam", None)
    if inner is None or int(getattr(inner, "latent_dim", -1)) != 32:
        raise ValueError("Loaded CD-LAM teacher does not expose a 32-D internal LAM.")
    return model, model_ops.encode_full


class CDLAMTeacherAdapter(nn.Module):
    """Frozen, non-serialized online adapter for released CD-LAM Stage-1 z_mu."""

    def __init__(
        self,
        *,
        acwm_root: str,
        lam_init_checkpoint: Optional[str | Path],
        stage1_checkpoint: str,
        asset_manifest: Optional[str] = None,
        teacher_device: str | torch.device = "cuda",
        teacher_dtype: Any = "bf16",
        pair_batch_size: int = 8,
        runtime_loader: Optional[Callable[..., tuple[nn.Module, Callable[..., Any]]]] = None,
        verify_sha256: bool = True,
    ):
        super().__init__()
        self.device = torch.device(teacher_device)
        self.dtype = _parse_dtype(teacher_dtype)
        self.pair_batch_size = int(pair_batch_size)
        if self.pair_batch_size <= 0:
            raise ValueError("`model.cdlam_distill.pair_batch_size` must be positive.")

        root = Path(acwm_root).expanduser().resolve()
        base_path = (
            Path(lam_init_checkpoint).expanduser().resolve()
            if lam_init_checkpoint is not None and str(lam_init_checkpoint).strip()
            else None
        )
        stage1_path = Path(stage1_checkpoint).expanduser().resolve()
        if not root.is_dir():
            raise FileNotFoundError(f"CD-LAM ACWM runtime root not found: {root}")
        if base_path is not None and not base_path.is_file():
            raise FileNotFoundError(f"CD-LAM base LAM checkpoint not found: {base_path}")
        if not stage1_path.is_file():
            raise FileNotFoundError(f"CD-LAM Stage-1 checkpoint not found: {stage1_path}")
        if base_path is not None and base_path == stage1_path:
            raise ValueError("CDLAM_LAM_INIT and CDLAM_STAGE1_LAM must be different checkpoints.")
        if stage1_path.parent.name == "pretrain" or (
            base_path is not None and base_path.parent.name == "pretrain"
        ):
            raise ValueError("CD-LAM models/pretrain/model.pt is a Stage-2 overlay, not a base LAM checkpoint.")

        manifest_info = validate_stage1_manifest(
            stage1_path,
            asset_manifest,
            verify_sha256=verify_sha256,
        )
        self.stage1_sha256 = str(manifest_info["release_sha256"])
        loader = runtime_loader or _default_runtime_loader
        lam, encode_full = loader(
            acwm_root=root,
            base_checkpoint=base_path,
            stage1_checkpoint=stage1_path,
            device=self.device,
            dtype=self.dtype,
        )
        lam.eval()
        lam.requires_grad_(False)
        object.__setattr__(self, "_lam_runtime", lam)
        object.__setattr__(self, "_encode_full_runtime", encode_full)
        self.eval()

    @property
    def lam(self) -> nn.Module:
        return object.__getattribute__(self, "_lam_runtime")

    def train(self, mode: bool = True):
        super().train(False)
        self.lam.eval()
        return self

    def forward(self, video: torch.Tensor) -> torch.Tensor:
        if video.ndim != 5 or tuple(video.shape[1:3]) != (3, 9):
            raise ValueError(
                "CD-LAM teacher video must be [B,3,9,240,320], "
                f"got {tuple(video.shape)}."
            )
        if tuple(int(size) for size in video.shape[-2:]) != (240, 320):
            raise ValueError(
                "CD-LAM teacher video must have spatial size 240x320, "
                f"got {tuple(video.shape[-2:])}."
            )
        if video.dtype != torch.uint8:
            raise TypeError(f"CD-LAM teacher video must be uint8, got {video.dtype}.")

        batch_size = int(video.shape[0])
        frames = video.permute(0, 2, 3, 4, 1).contiguous()
        pairs = torch.stack((frames[:, :-1], frames[:, 1:]), dim=2)
        pairs = pairs.reshape(batch_size * 8, 2, 240, 320, 3)
        outputs = []
        encode_full = object.__getattribute__(self, "_encode_full_runtime")
        device_type = self.device.type
        autocast_enabled = self.dtype in {torch.bfloat16, torch.float16} and device_type in {
            "cuda",
            "cpu",
        }
        with torch.inference_mode():
            for start in range(0, int(pairs.shape[0]), self.pair_batch_size):
                chunk = pairs[start : start + self.pair_batch_size].to(
                    device=self.device, dtype=torch.float32, non_blocking=True
                ).div_(255.0)
                with torch.autocast(
                    device_type=device_type,
                    dtype=self.dtype,
                    enabled=autocast_enabled,
                ):
                    encoded = encode_full(self.lam.lam, chunk, sample=False, use_ckpt=False)
                z_mu = encoded["z_mu"].float()
                if tuple(z_mu.shape) != (int(chunk.shape[0]), 32):
                    raise ValueError(
                        "CD-LAM encode_full z_mu shape mismatch: "
                        f"got {tuple(z_mu.shape)}, expected {(int(chunk.shape[0]), 32)}."
                    )
                if not torch.isfinite(z_mu).all():
                    raise ValueError("CD-LAM encode_full returned NaN/Inf z_mu.")
                outputs.append(z_mu.detach())
        return torch.cat(outputs, dim=0).reshape(batch_size, 8, 32)
