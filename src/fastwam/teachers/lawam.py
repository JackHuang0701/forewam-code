from __future__ import annotations

import hashlib
import json
import os
import sys
import uuid
from pathlib import Path
from typing import Any, Mapping

import torch
import torch.nn.functional as F


LAWAM_CACHE_SCHEMA_VERSION = 1
LAWAM_PREPROCESSING_VERSION = 1
LAWAM_TEACHER_INPUT_MODES = ("concat_multi_camera", "image_only")


def normalize_lawam_teacher_input_mode(value: Any) -> str:
    mode = str(value).strip().lower()
    if mode not in LAWAM_TEACHER_INPUT_MODES:
        raise ValueError(
            "LaWAM teacher input mode must be one of "
            f"{list(LAWAM_TEACHER_INPUT_MODES)}, got {value!r}."
        )
    return mode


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


def _canonical_json_bytes(value: Any) -> bytes:
    return json.dumps(
        _canonical_json_value(value),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("ascii")


def sha256_file(path: str | Path) -> str:
    path = Path(path).expanduser().resolve()
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_lawam_dtype(value: Any) -> torch.dtype:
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
        raise ValueError(f"Unsupported LaWAM teacher dtype: {value!r}.")
    return mapping[key]


def load_lawam_teacher(
    *,
    lam_root: str | Path | None,
    checkpoint_path: str | Path,
    yaml_path: str | Path,
    device: str | torch.device,
    dtype: Any = torch.float32,
) -> torch.nn.Module:
    if lam_root is not None and str(lam_root).strip():
        root = Path(lam_root).expanduser().resolve()
        import_root = root.parent if root.name == "latent_action_model" else root
        if str(import_root) not in sys.path:
            sys.path.insert(0, str(import_root))
    try:
        from latent_action_model.core.lam_model import load_latent_action_model
    except ImportError as exc:
        raise ImportError(
            "Cannot import `latent_action_model`. Set `--lam-root` to the LaWAM "
            "repository's `latent_action_model` directory or add its parent to PYTHONPATH."
        ) from exc

    checkpoint = Path(checkpoint_path).expanduser().resolve()
    yaml = Path(yaml_path).expanduser().resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(f"LaWAM checkpoint not found: {checkpoint}")
    if not yaml.is_file():
        raise FileNotFoundError(f"LaWAM YAML not found: {yaml}")
    teacher = load_latent_action_model(str(checkpoint), str(yaml))
    teacher = teacher.to(device=torch.device(device), dtype=parse_lawam_dtype(dtype)).eval()
    teacher.requires_grad_(False)
    return teacher


def lawam_teacher_num_frames(teacher: torch.nn.Module) -> int:
    encoder = getattr(teacher, "encoder", None)
    return int(
        getattr(encoder, "num_frames", 0)
        or getattr(teacher, "num_frames", 0)
        or 2
    )


def lawam_teacher_image_hw(teacher: torch.nn.Module) -> tuple[int, int]:
    image_hw = getattr(teacher, "image_hw", (256, 256))
    return int(image_hw[0]), int(image_hw[1])


def prepare_lawam_teacher_video(
    raw_video: torch.Tensor,
    teacher: torch.nn.Module,
    *,
    fallback_device: str | torch.device = "cpu",
    fallback_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Convert FastWAM's [B,3,T,H,W] [-1,1] sample to LaWAM input."""
    if raw_video.ndim != 5 or int(raw_video.shape[1]) != 3:
        raise ValueError(
            "`raw_video` must have shape [B,3,T,H,W], "
            f"got {tuple(raw_video.shape)}."
        )

    expected_t = lawam_teacher_num_frames(teacher)
    cur_t = int(raw_video.shape[2])
    if cur_t < expected_t:
        raise ValueError(
            f"LaWAM temporal mismatch: FastWAM video T={cur_t}, "
            f"teacher expects num_frames={expected_t}."
        )
    if cur_t == expected_t:
        indices = torch.arange(cur_t, device=raw_video.device)
    else:
        indices = torch.linspace(
            0, cur_t - 1, steps=expected_t, device=raw_video.device
        ).round().long()

    teacher_param = next(teacher.parameters(), None)
    teacher_device = (
        teacher_param.device if teacher_param is not None else torch.device(fallback_device)
    )
    teacher_dtype = teacher_param.dtype if teacher_param is not None else fallback_dtype
    video = raw_video.to(device=teacher_device, dtype=torch.float32, non_blocking=True)
    video = video.index_select(2, indices.to(device=teacher_device))
    video = ((video + 1.0) * 0.5).clamp(0.0, 1.0)
    video = video.permute(0, 2, 1, 3, 4).contiguous()

    height, width = lawam_teacher_image_hw(teacher)
    batch, frames, channels, source_h, source_w = video.shape
    video_4d = video.reshape(batch * frames, channels, source_h, source_w)
    video_4d = F.interpolate(
        video_4d, size=(height, width), mode="bilinear", align_corners=False
    )
    video = video_4d.reshape(batch, frames, channels, height, width)
    mean = video.new_tensor([0.485, 0.456, 0.406]).view(1, 1, 3, 1, 1)
    std = video.new_tensor([0.229, 0.224, 0.225]).view(1, 1, 3, 1, 1)
    return ((video - mean) / std).to(dtype=teacher_dtype)


def extract_lawam_latent_action(
    teacher: torch.nn.Module,
    raw_video: torch.Tensor,
    *,
    latent_dim: int = 32,
) -> torch.Tensor:
    teacher_video = prepare_lawam_teacher_video(raw_video, teacher)
    teacher.eval()
    # The training loop runs under BF16 autocast, but the optional LaWAM
    # teacher may be kept in FP32. Keep its whole forward in the configured
    # teacher dtype so FP32 normalization weights never receive BF16 inputs.
    with torch.inference_mode(), torch.autocast(
        device_type=teacher_video.device.type, enabled=False
    ):
        output = teacher.get_latent_action(
            videos=teacher_video,
            states=None,
            dec_videos=teacher_video,
            predict_future_frame=False,
            embodiment_ids=None,
        )
    # Materialize a normal tensor outside inference mode so the target can
    # participate in losses whose prediction branch requires autograd.
    target = output["quantized"].detach().clone()
    expected = (int(raw_video.shape[0]), 1, int(latent_dim))
    if tuple(target.shape) != expected:
        raise ValueError(
            "LAM teacher quantized target shape mismatch: "
            f"got={tuple(target.shape)}, expected={expected}."
        )
    if not torch.isfinite(target).all():
        raise ValueError("LaWAM quantized target contains NaN/Inf.")
    return target


def build_lawam_cache_manifest(
    *,
    checkpoint_path: str | Path,
    yaml_path: str | Path,
    teacher: torch.nn.Module,
    latent_dim: int = 32,
    teacher_camera_key: str = "image",
    teacher_input_mode: str = "image_only",
    dataset_identity: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    checkpoint = Path(checkpoint_path).expanduser().resolve()
    yaml = Path(yaml_path).expanduser().resolve()
    code_dim = int(getattr(teacher, "code_dim", 0) or 0)
    if code_dim != int(latent_dim):
        raise ValueError(
            f"LaWAM teacher code_dim={code_dim}, expected latent_dim={int(latent_dim)}."
        )
    teacher_input_mode = normalize_lawam_teacher_input_mode(teacher_input_mode)
    if teacher_input_mode != "image_only":
        raise ValueError("LaWAM offline cache extraction requires teacher_input_mode='image_only'.")
    manifest = {
        "cache_schema_version": LAWAM_CACHE_SCHEMA_VERSION,
        "teacher_type": "lawam",
        "teacher_target": "quantized",
        "checkpoint_sha256": sha256_file(checkpoint),
        "yaml_sha256": sha256_file(yaml),
        "latent_dim": int(latent_dim),
        "teacher_input_mode": teacher_input_mode,
        "preprocessing": {
            "version": LAWAM_PREPROCESSING_VERSION,
            "source": "RobotVideoDataset.lawam_teacher_video:[3,T,H,W]:range[-1,1]",
            "teacher_camera_key": str(teacher_camera_key),
            "temporal_sampling": "round(linspace(0,T-1,teacher_num_frames))",
            "teacher_num_frames": lawam_teacher_num_frames(teacher),
            "teacher_image_hw": list(lawam_teacher_image_hw(teacher)),
            "resize": "bilinear:align_corners=false",
            "normalization_mean": [0.485, 0.456, 0.406],
            "normalization_std": [0.229, 0.224, 0.225],
        },
    }
    if dataset_identity is not None:
        manifest["dataset_identity"] = _canonical_json_value(dataset_identity)
    return manifest


def lawam_manifest_teacher_input_mode(manifest: Mapping[str, Any]) -> str:
    mode = manifest.get("teacher_input_mode")
    if mode is not None:
        return normalize_lawam_teacher_input_mode(mode)
    preprocessing = manifest.get("preprocessing", {})
    if isinstance(preprocessing, Mapping) and preprocessing.get("teacher_camera_key"):
        return "image_only"
    raise ValueError("LaWAM cache manifest is missing its teacher input mode.")


def lawam_manifest_digest(manifest: Mapping[str, Any]) -> str:
    content = {key: value for key, value in manifest.items() if key != "manifest_digest"}
    return hashlib.sha256(_canonical_json_bytes(content)).hexdigest()


def ensure_lawam_cache_manifest(
    cache_root: str | Path,
    manifest: Mapping[str, Any],
) -> dict[str, Any]:
    root = Path(cache_root).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    normalized = _canonical_json_value(manifest)
    normalized["manifest_digest"] = lawam_manifest_digest(normalized)
    path = root / "manifest.json"
    if path.is_file():
        existing = load_lawam_cache_manifest(root)
        if existing != normalized:
            raise ValueError(
                f"Existing LaWAM cache manifest does not match this teacher/config: {path}"
            )
        return existing

    tmp = root / f".manifest.json.tmp.{uuid.uuid4().hex}"
    with tmp.open("w", encoding="ascii") as handle:
        json.dump(normalized, handle, sort_keys=True, indent=2, ensure_ascii=True)
        handle.write("\n")
    os.replace(tmp, path)
    return normalized


def load_lawam_cache_manifest(cache_root: str | Path) -> dict[str, Any]:
    path = Path(cache_root).expanduser().resolve() / "manifest.json"
    if not path.is_file():
        raise FileNotFoundError(f"LaWAM cache manifest not found: {path}")
    with path.open("r", encoding="ascii") as handle:
        manifest = _canonical_json_value(json.load(handle))
    expected_digest = lawam_manifest_digest(manifest)
    if manifest.get("manifest_digest") != expected_digest:
        raise ValueError(f"LaWAM cache manifest digest mismatch: {path}")
    if int(manifest.get("cache_schema_version", -1)) != LAWAM_CACHE_SCHEMA_VERSION:
        raise ValueError(f"Unsupported LaWAM cache schema in {path}.")
    if lawam_manifest_teacher_input_mode(manifest) != "image_only":
        raise ValueError(f"LaWAM offline cache must use image_only teacher input: {path}")
    return manifest


def canonical_lawam_sample_identity(
    *,
    dataset_identity: Any,
    dataset_index: Any,
    sample_idx: Any,
    episode_index: Any,
    frame_index: Any,
    global_sample_stride: int,
    action_video_freq_ratio: int,
    video_sample_indices: list[int] | tuple[int, ...],
    camera_keys: list[str] | tuple[str, ...],
    teacher_camera_key: str,
    concat_multi_camera: str | None,
    video_size: list[int] | tuple[int, int],
) -> dict[str, Any]:
    return _canonical_json_value(
        {
            "dataset_identity": dataset_identity,
            "dataset_index": dataset_index,
            "sample_idx": sample_idx,
            "episode_index": episode_index,
            "frame_index": frame_index,
            "global_sample_stride": int(global_sample_stride),
            "action_video_freq_ratio": int(action_video_freq_ratio),
            "video_sample_indices": list(video_sample_indices),
            "camera_keys": list(camera_keys),
            "teacher_camera_key": str(teacher_camera_key),
            "concat_multi_camera": concat_multi_camera,
            "video_size": list(video_size),
        }
    )


def _cache_identity(
    sample_identity: Mapping[str, Any], manifest: Mapping[str, Any]
) -> dict[str, Any]:
    return _canonical_json_value(
        {
            "cache_schema_version": LAWAM_CACHE_SCHEMA_VERSION,
            "manifest_digest": manifest["manifest_digest"],
            "teacher_target": "quantized",
            "sample": sample_identity,
        }
    )


def lawam_cache_key(identity: Mapping[str, Any]) -> str:
    return hashlib.sha256(_canonical_json_bytes(identity)).hexdigest()


def _cache_path(cache_root: str | Path, key: str) -> Path:
    return Path(cache_root).expanduser().resolve() / key[:2] / f"{key}.pt"


def save_lawam_cache(
    cache_root: str | Path,
    sample_identity: Mapping[str, Any],
    latent_action: torch.Tensor,
    *,
    manifest: Mapping[str, Any] | None = None,
    overwrite: bool = False,
) -> Path:
    manifest = (
        load_lawam_cache_manifest(cache_root) if manifest is None else _canonical_json_value(manifest)
    )
    identity = _cache_identity(sample_identity, manifest)
    key = lawam_cache_key(identity)
    path = _cache_path(cache_root, key)
    if path.is_file() and not overwrite:
        load_lawam_cache(cache_root, sample_identity, manifest=manifest)
        return path

    target = torch.as_tensor(latent_action).detach().to(device="cpu", dtype=torch.float32)
    latent_dim = int(manifest["latent_dim"])
    if tuple(target.shape) != (1, latent_dim):
        raise ValueError(
            f"LaWAM cache target must be [1,{latent_dim}], got {tuple(target.shape)}."
        )
    if not torch.isfinite(target).all():
        raise ValueError("LaWAM cache target contains NaN/Inf.")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.tmp.{uuid.uuid4().hex}"
    torch.save(
        {"latent_action": target, "metadata": identity, "cache_key": key},
        tmp,
    )
    os.replace(tmp, path)
    return path


def load_lawam_cache(
    cache_root: str | Path,
    expected_sample_identity: Mapping[str, Any],
    *,
    manifest: Mapping[str, Any] | None = None,
) -> torch.Tensor:
    manifest = (
        load_lawam_cache_manifest(cache_root) if manifest is None else _canonical_json_value(manifest)
    )
    expected = _cache_identity(expected_sample_identity, manifest)
    key = lawam_cache_key(expected)
    path = _cache_path(cache_root, key)
    if not path.is_file():
        raise FileNotFoundError(f"Missing LaWAM LA cache for identity {key}: {path}")
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict):
        raise ValueError(f"LaWAM cache payload must be a mapping: {path}")
    if payload.get("cache_key") != key or _canonical_json_value(payload.get("metadata")) != expected:
        raise ValueError(f"LaWAM cache metadata identity mismatch: {path}")
    target = torch.as_tensor(payload.get("latent_action"), dtype=torch.float32)
    latent_dim = int(manifest["latent_dim"])
    if tuple(target.shape) != (1, latent_dim):
        raise ValueError(
            f"LaWAM cache target must be [1,{latent_dim}], got {tuple(target.shape)}: {path}"
        )
    if not torch.isfinite(target).all():
        raise ValueError(f"LaWAM cache target contains NaN/Inf: {path}")
    return target
