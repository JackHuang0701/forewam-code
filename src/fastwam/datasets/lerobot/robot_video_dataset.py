import hashlib
import json
import os
from typing import List, Optional
import time
import numpy as np
import traceback
import torch
import torchvision.transforms.functional as transforms_F
from contextlib import contextmanager

from omegaconf import DictConfig, OmegaConf

from hydra.utils import instantiate
from .base_lerobot_dataset import BaseLerobotDataset
from .utils.normalizer import save_dataset_stats_to_json, load_dataset_stats_from_json
from ..dataset_utils import ResizeSmallestSideAspectPreserving, CenterCrop, Normalize
from fastwam.utils.logging_config import get_logger
from fastwam.utils import misc, pytorch_utils
from fastwam.teachers.cdlam import (
    CDLAM_PREPROCESSING_DIGEST,
    canonical_sample_identity,
    load_cdlam_cache,
)
from fastwam.teachers.lawam import (
    canonical_lawam_sample_identity,
    lawam_manifest_teacher_input_mode,
    load_lawam_cache,
    load_lawam_cache_manifest,
    normalize_lawam_teacher_input_mode,
)
from accelerate import PartialState
logger = get_logger(__name__)


DEFAULT_PROMPT = "A video recorded from a robot's point of view executing the following instruction: {task}"


def _replace_root_prefix(value: str, current_root: str, original_root: str) -> str:
    value = os.path.normpath(str(value))
    current_root = os.path.normpath(os.path.abspath(os.path.expanduser(current_root)))
    original_root = os.path.normpath(os.path.abspath(os.path.expanduser(original_root)))

    if value == current_root:
        return original_root
    if not value.startswith(current_root + os.sep):
        raise ValueError(
            f"Dataset path {value!r} is outside relocation root {current_root!r}."
        )
    return original_root + value[len(current_root):]


def _relocated_dataset_identity(
    identity_records,
    sampling_config,
    *,
    current_root: str,
    original_root: str,
):
    relocated_records = [
        {
            **record,
            "root": _replace_root_prefix(record["root"], current_root, original_root),
            "repo_id": _replace_root_prefix(record["repo_id"], current_root, original_root),
        }
        for record in identity_records
    ]
    metadata_digest = hashlib.sha256(
        json.dumps(relocated_records, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    return {
        "dataset_roots": [record["root"] for record in relocated_records],
        "repo_ids": [record["repo_id"] for record in relocated_records],
        "metadata_digest": metadata_digest,
        "sampling_config": sampling_config,
    }


class RobotVideoDataset(torch.utils.data.Dataset):
    def __init__(
        self,
        dataset_dirs,
        shape_meta,
        num_frames=33,
        video_size=[384, 640],
        camera_key=None,
        processor=None,
        text_embedding_cache_dir=None,
        context_len=128,
        pretrained_norm_stats=None,
        val_set_proportion=0.05,
        is_training_set=False,
        split_seed: int = 42,
        expected_fps: Optional[int] = None,
        expected_total_episodes: Optional[int] = None,
        episode_index_ranges: Optional[List[List[int]]] = None,
        global_sample_stride=1,
        action_video_freq_ratio: int = 1,
        skip_padding_as_possible: bool = False,
        max_padding_retry: int = 3,
        concat_multi_camera: str = "horizontal", # "horizontal", "vertical", "robotwin", or None
        override_instruction: Optional[str] = None, # whether to hardcode a specific instruction for all samples, for debugging
        dynamics_geometry_cache_root: Optional[str] = None,
        dynamics_geometry_required: bool = False,
        video_backend: Optional[str] = None,
        return_dila_teacher_video: bool = False,
        cdlam_teacher_mode: str = "disabled",
        return_cdlam_teacher_video: bool = False,
        cdlam_offline_z_cache: Optional[str] = None,
        cdlam_stage1_sha256: Optional[str] = None,
        cdlam_preprocessing_digest: Optional[str] = None,
        lawam_cache_mode: str = "disabled",
        lawam_offline_cache: Optional[str] = None,
        return_lawam_teacher_video: bool = False,
        lawam_main_camera_key: str = "image",
        lawam_teacher_input_mode: str = "image_only",
        lawam_cache_original_dataset_root: Optional[str] = None,
        lawam_cache_current_dataset_root: Optional[str] = None,
        text_cache_encoder_id: str = "wan22ti2v5b",
    ):
        shape_meta = OmegaConf.to_container(shape_meta, resolve=True)
        if episode_index_ranges is not None:
            episode_index_ranges = [
                [int(value) for value in bounds]
                for bounds in episode_index_ranges
            ]
        self.lerobot_dataset = BaseLerobotDataset(
            dataset_dirs=dataset_dirs,
            shape_meta=shape_meta,
            obs_size=num_frames,
            action_size=num_frames - 1,
            val_set_proportion=val_set_proportion,
            is_training_set=is_training_set,
            seed=split_seed,
            expected_fps=expected_fps,
            expected_total_episodes=expected_total_episodes,
            episode_index_ranges=episode_index_ranges,
            global_sample_stride=global_sample_stride,
            video_backend=video_backend,
        )
    
        self.num_frames = num_frames
        self.action_video_freq_ratio = action_video_freq_ratio
        
        assert (num_frames - 1) % self.action_video_freq_ratio == 0, \
            f"num_frames-1 must be divisible by action_video_freq_ratio, got {num_frames - 1} and {self.action_video_freq_ratio}"
        assert ((num_frames - 1) // self.action_video_freq_ratio) % 4 == 0, \
            f"video frames must be divisible by 4 for tokenization, got {(num_frames - 1) // self.action_video_freq_ratio}"
        self.video_sample_indices = list(range(0, num_frames, self.action_video_freq_ratio))

        self.camera_key = camera_key
        self.lerobot_dataset._set_return_images(True)

        self.video_size = video_size
        self.text_embedding_cache_dir = text_embedding_cache_dir
        self.context_len = context_len
        self.text_cache_encoder_id = str(text_cache_encoder_id).strip()
        if not self.text_cache_encoder_id:
            raise ValueError("text_cache_encoder_id must be a non-empty string.")
        self.skip_padding_as_possible = skip_padding_as_possible
        self.max_padding_retry = max_padding_retry
        self.concat_multi_camera = concat_multi_camera
        self.override_instruction = override_instruction
        self.dynamics_geometry_cache_root = dynamics_geometry_cache_root
        self.dynamics_geometry_required = bool(dynamics_geometry_required)
        self.return_dila_teacher_video = bool(return_dila_teacher_video)
        self.cdlam_teacher_mode = str(cdlam_teacher_mode).strip().lower()
        if self.cdlam_teacher_mode not in {"disabled", "online", "offline_cache"}:
            raise ValueError(
                "`cdlam_teacher_mode` must be one of ['disabled', 'online', 'offline_cache'], "
                f"got {self.cdlam_teacher_mode!r}."
            )
        self.return_cdlam_teacher_video = bool(return_cdlam_teacher_video)
        self.cdlam_offline_z_cache = cdlam_offline_z_cache
        self.cdlam_stage1_sha256 = (
            None
            if cdlam_stage1_sha256 is None or not str(cdlam_stage1_sha256).strip()
            else str(cdlam_stage1_sha256).strip().lower()
        )
        self.cdlam_preprocessing_digest = (
            CDLAM_PREPROCESSING_DIGEST
            if cdlam_preprocessing_digest is None or not str(cdlam_preprocessing_digest).strip()
            else str(cdlam_preprocessing_digest).strip()
        )
        if self.cdlam_teacher_mode != "disabled":
            if (self.num_frames, int(self.action_video_freq_ratio)) != (33, 4):
                raise ValueError(
                    "CD-LAM distillation requires 33 source frames with "
                    "action_video_freq_ratio=4 (sample indices [0,4,...,32]); "
                    f"got num_frames={self.num_frames}, "
                    f"action_video_freq_ratio={self.action_video_freq_ratio}."
                )
            if self.cdlam_preprocessing_digest != CDLAM_PREPROCESSING_DIGEST:
                raise ValueError(
                    "CD-LAM preprocessing digest does not match the official raw RGB "
                    f"contract: expected {CDLAM_PREPROCESSING_DIGEST}, "
                    f"got {self.cdlam_preprocessing_digest}."
                )
            stage1_digest = self.cdlam_stage1_sha256
            if stage1_digest is not None and (
                len(stage1_digest) != 64
                or any(char not in "0123456789abcdef" for char in stage1_digest)
            ):
                raise ValueError("cdlam_stage1_sha256 must be a lowercase 64-character SHA-256.")
            if self.cdlam_teacher_mode == "offline_cache" and stage1_digest is None:
                raise ValueError(
                    "CD-LAM offline cache mode requires a 64-character cdlam_stage1_sha256."
                )
        if self.cdlam_teacher_mode == "online" and not self.return_cdlam_teacher_video:
            raise ValueError("CD-LAM online data mode requires `return_cdlam_teacher_video=true`.")
        if self.cdlam_teacher_mode != "online" and self.return_cdlam_teacher_video:
            raise ValueError(
                "`return_cdlam_teacher_video` is only valid with `cdlam_teacher_mode=online`."
            )
        if self.cdlam_teacher_mode == "offline_cache":
            if not self.cdlam_offline_z_cache:
                raise ValueError(
                    "CD-LAM offline cache mode requires `cdlam_offline_z_cache`."
                )
        self.lawam_cache_mode = str(lawam_cache_mode).strip().lower()
        if self.lawam_cache_mode not in {"disabled", "identity_only", "offline_cache"}:
            raise ValueError(
                "`lawam_cache_mode` must be one of "
                "['disabled', 'identity_only', 'offline_cache'], "
                f"got {self.lawam_cache_mode!r}."
            )
        self.lawam_offline_cache = lawam_offline_cache
        self.return_lawam_teacher_video = bool(return_lawam_teacher_video)
        self.lawam_main_camera_key = str(lawam_main_camera_key)
        self.lawam_teacher_input_mode = normalize_lawam_teacher_input_mode(
            lawam_teacher_input_mode
        )
        if self.lawam_cache_mode != "disabled" and self.lawam_teacher_input_mode != "image_only":
            raise ValueError("LaWAM cache modes require `lawam_teacher_input_mode=image_only`.")
        self.lawam_cache_manifest = None
        if self.lawam_cache_mode == "offline_cache":
            if not self.lawam_offline_cache:
                raise ValueError(
                    "LaWAM offline cache mode requires `lawam_offline_cache`."
                )
            self.lawam_cache_manifest = load_lawam_cache_manifest(
                self.lawam_offline_cache
            )
            manifest_input_mode = lawam_manifest_teacher_input_mode(
                self.lawam_cache_manifest
            )
            if manifest_input_mode != self.lawam_teacher_input_mode:
                raise ValueError(
                    "LaWAM cache teacher input mode does not match the dataset: "
                    f"cache={manifest_input_mode}, dataset={self.lawam_teacher_input_mode}."
                )
        if self.return_lawam_teacher_video and self.lawam_cache_mode == "offline_cache":
            raise ValueError(
                "`return_lawam_teacher_video=true` is only valid during LaWAM "
                "online teacher execution or cache extraction, not offline cache lookup."
            )
        self.lerobot_dataset.dataset_identity = {
            **self.lerobot_dataset.dataset_identity,
            "sampling_config": {
                "num_frames": self.num_frames,
                "action_video_freq_ratio": int(self.action_video_freq_ratio),
                "global_sample_stride": int(global_sample_stride),
                "val_set_proportion": float(val_set_proportion),
                "is_training_set": bool(is_training_set),
                "skip_padding_as_possible": bool(skip_padding_as_possible),
                "max_padding_retry": int(max_padding_retry),
                "camera_key": camera_key,
                "concat_multi_camera": concat_multi_camera,
                "sample_indices": list(self.video_sample_indices),
                "episode_index_ranges": episode_index_ranges,
            },
        }
        if self.lawam_cache_manifest is not None:
            expected_dataset_identity = self.lawam_cache_manifest.get("dataset_identity")
            current_dataset_identity = self.lerobot_dataset.dataset_identity
            has_original_root = bool(lawam_cache_original_dataset_root)
            has_current_root = bool(lawam_cache_current_dataset_root)
            if has_original_root != has_current_root:
                raise ValueError(
                    "Both lawam_cache_original_dataset_root and "
                    "lawam_cache_current_dataset_root must be provided together."
                )
            if expected_dataset_identity != current_dataset_identity and has_original_root:
                relocated_identity = _relocated_dataset_identity(
                    self.lerobot_dataset.dataset_identity_records,
                    current_dataset_identity["sampling_config"],
                    current_root=lawam_cache_current_dataset_root,
                    original_root=lawam_cache_original_dataset_root,
                )
                if relocated_identity != expected_dataset_identity:
                    # Caches created before the identity hardening patch do not
                    # contain info_sha256 in their metadata digest and do not
                    # have the later episode_index_ranges sampling field.  Keep
                    # accepting that contract only when its complete legacy
                    # identity matches the manifest exactly.
                    legacy_records = [
                        {
                            key: value
                            for key, value in record.items()
                            if key != "info_sha256"
                        }
                        for record in self.lerobot_dataset.dataset_identity_records
                    ]
                    legacy_sampling_config = {
                        key: value
                        for key, value in current_dataset_identity["sampling_config"].items()
                        if key != "episode_index_ranges"
                    }
                    relocated_identity = _relocated_dataset_identity(
                        legacy_records,
                        legacy_sampling_config,
                        current_root=lawam_cache_current_dataset_root,
                        original_root=lawam_cache_original_dataset_root,
                    )
                    legacy_identity_match = relocated_identity == expected_dataset_identity
                else:
                    legacy_identity_match = False
                if relocated_identity == expected_dataset_identity:
                    logger.warning(
                        "Validated LaWAM cache dataset-root relocation%s: %s -> %s",
                        " using the legacy identity contract" if legacy_identity_match else "",
                        lawam_cache_original_dataset_root,
                        lawam_cache_current_dataset_root,
                    )
                    self.lerobot_dataset.dataset_identity = expected_dataset_identity
                    current_dataset_identity = expected_dataset_identity
            if expected_dataset_identity != current_dataset_identity:
                raise ValueError(
                    "LaWAM cache manifest dataset identity does not match the current "
                    "LIBERO training data and sampling config."
                )
        self.dila_main_camera_index = 0
        self.lawam_main_camera_index = 0
        image_specs = list(shape_meta.get("images", []))
        lawam_camera_indices = [
            index
            for index, spec in enumerate(image_specs)
            if str(spec.get("key", "")) == self.lawam_main_camera_key
        ]
        if self.lawam_cache_mode != "disabled" or self.return_lawam_teacher_video:
            if len(lawam_camera_indices) != 1:
                raise ValueError(
                    "LaWAM cache mode requires exactly one teacher camera "
                    f"`{self.lawam_main_camera_key}` in shape_meta.images."
                )
            self.lawam_main_camera_index = lawam_camera_indices[0]
        if self.return_dila_teacher_video:
            main_camera_indices = [
                index for index, spec in enumerate(image_specs) if str(spec.get("key", "")) == "image"
            ]
            if len(main_camera_indices) != 1:
                raise ValueError(
                    "`return_dila_teacher_video=true` requires exactly one main camera with "
                    "`shape_meta.images[].key=image`."
                )
            self.dila_main_camera_index = main_camera_indices[0]
        if self.dynamics_geometry_required and not self.dynamics_geometry_cache_root:
            raise ValueError("`dynamics_geometry_required=true` requires `dynamics_geometry_cache_root`.")

        self.resize_transform = ResizeSmallestSideAspectPreserving(
            args={"img_w": self.video_size[1], "img_h": self.video_size[0]},
        )
        self.crop_transform = CenterCrop(
            args={"img_w": self.video_size[1], "img_h": self.video_size[0]},
        )
        self.normalize_transform = Normalize(
            args={"mean": 0.5, "std": 0.5},
        )
        if processor is not None:
            if isinstance(processor, DictConfig):
                processor = instantiate(processor)
            if self.cdlam_teacher_mode == "online" and not bool(
                getattr(processor, "return_cdlam_teacher_video", False)
            ):
                raise ValueError(
                    "CD-LAM online data mode requires "
                    "`processor.return_cdlam_teacher_video=true`."
                )
            if not pretrained_norm_stats:
                if not is_training_set:
                    raise ValueError("pretrained_norm_stats must be provided for validation/test sets since we don't want to calculate stats on them.")
                if PartialState().is_main_process:
                    logger.info("Calculating dataset stats for normalization...")
                    dataset_stats = self.lerobot_dataset.get_dataset_stats(processor)
                    work_dir = misc.get_work_dir()
                    save_dataset_stats_to_json(dataset_stats, os.path.join(work_dir, "dataset_stats.json"))
                else:
                    dataset_stats = None
                if torch.distributed.is_available() and torch.distributed.is_initialized():
                    obj_list = [dataset_stats]
                    torch.distributed.broadcast_object_list(obj_list, src=0)
                    dataset_stats = obj_list[0]
            else:
                dataset_stats = load_dataset_stats_from_json(pretrained_norm_stats)
                logger.info(f"Using dataset stats: {pretrained_norm_stats}")
                if PartialState().is_main_process:
                    work_dir = misc.get_work_dir()
                    save_dataset_stats_to_json(dataset_stats, os.path.join(work_dir, "dataset_stats.json"))

            processor.set_normalizer_from_stats(dataset_stats)
            self.lerobot_dataset.set_processor(processor)

    def __len__(self):
        return len(self.lerobot_dataset)

    @staticmethod
    def _prepare_dila_teacher_video(main_camera: torch.Tensor) -> torch.Tensor:
        if main_camera.ndim != 4 or int(main_camera.shape[1]) != 3:
            raise ValueError(
                "DiLA main-camera video must be [T,3,H,W], "
                f"got {tuple(main_camera.shape)}."
            )
        if not torch.is_floating_point(main_camera):
            main_camera = main_camera.float().div(255.0)
        if float(main_camera.min()) < -1e-5 or float(main_camera.max()) > 1.0 + 1e-5:
            raise ValueError("DiLA main-camera source must be in [0,1] before normalization.")
        main_camera = transforms_F.resize(
            main_camera,
            size=[224, 224],
            interpolation=transforms_F.InterpolationMode.BILINEAR,
            antialias=True,
        )
        main_camera = main_camera.sub(0.5).div(0.5)
        return main_camera.permute(1, 0, 2, 3).contiguous()

    def _dynamics_geometry_cache_path(self, sample_idx: int) -> Optional[str]:
        if not self.dynamics_geometry_cache_root:
            return None
        return os.path.join(self.dynamics_geometry_cache_root, f"{int(sample_idx):08d}.pt")

    def _load_dynamics_geometry_cache(self, sample_idx: int) -> Optional[dict[str, torch.Tensor]]:
        path = self._dynamics_geometry_cache_path(sample_idx)
        if path is None:
            if self.dynamics_geometry_required:
                raise ValueError("Dynamics geometry cache is required but no cache root is configured.")
            return None
        if not os.path.exists(path):
            if self.dynamics_geometry_required:
                raise FileNotFoundError(f"Missing dynamics geometry cache for sample index {sample_idx}: {path}")
            return None

        payload = torch.load(path, map_location="cpu")
        if torch.is_tensor(payload):
            tokens = payload
            mask = None
        elif isinstance(payload, dict):
            tokens = payload.get("dynamics_geometry_tokens", payload.get("tokens", None))
            mask = payload.get("dynamics_geometry_mask", payload.get("mask", None))
        else:
            raise ValueError(f"Unsupported dynamics geometry cache payload type in {path}: {type(payload)}")

        if not torch.is_tensor(tokens):
            raise ValueError(f"Dynamics geometry cache must contain tensor tokens: {path}")
        if tokens.ndim != 2 or int(tokens.shape[-1]) != 3:
            raise ValueError(
                "Dynamics geometry cache tokens must have shape [num_dynamics_tokens, 3], "
                f"got {tuple(tokens.shape)} in {path}."
            )
        out = {"dynamics_geometry_tokens": tokens.to(dtype=torch.float32)}

        if mask is not None:
            if not torch.is_tensor(mask):
                mask = torch.as_tensor(mask)
            if mask.ndim != 1 or int(mask.shape[0]) != int(tokens.shape[0]):
                raise ValueError(
                    "Dynamics geometry cache mask must have shape [num_dynamics_tokens], "
                    f"got {tuple(mask.shape)} for tokens {tuple(tokens.shape)} in {path}."
                )
            out["dynamics_geometry_mask"] = mask.to(dtype=torch.bool)
        return out

    def _cdlam_cache_identity(self, sample: dict, sample_idx: int) -> dict:
        missing = [
            key
            for key in ("dataset_identity", "dataset_index", "episode_index", "frame_index")
            if key not in sample
        ]
        if missing:
            raise ValueError(f"CD-LAM cache identity is missing sample metadata: {missing}.")
        return canonical_sample_identity(
            dataset_identity=sample["dataset_identity"],
            dataset_index=sample["dataset_index"],
            sample_idx=sample_idx,
            episode_index=sample["episode_index"],
            frame_index=sample["frame_index"],
            global_sample_stride=self.lerobot_dataset.global_sample_stride,
            action_video_freq_ratio=self.action_video_freq_ratio,
            stage1_sha256=self.cdlam_stage1_sha256,
            preprocessing_digest=self.cdlam_preprocessing_digest,
        )

    def _lawam_cache_identity(self, sample: dict, sample_idx: int) -> dict:
        missing = [
            key
            for key in ("dataset_identity", "dataset_index", "episode_index", "frame_index")
            if key not in sample
        ]
        if missing:
            raise ValueError(f"LaWAM cache identity is missing sample metadata: {missing}.")
        return canonical_lawam_sample_identity(
            dataset_identity=sample["dataset_identity"],
            dataset_index=sample["dataset_index"],
            sample_idx=sample_idx,
            episode_index=sample["episode_index"],
            frame_index=sample["frame_index"],
            global_sample_stride=self.lerobot_dataset.global_sample_stride,
            action_video_freq_ratio=self.action_video_freq_ratio,
            video_sample_indices=self.video_sample_indices,
            camera_keys=[str(meta["key"]) for meta in self.lerobot_dataset.image_meta],
            teacher_camera_key=self.lawam_main_camera_key,
            concat_multi_camera=self.concat_multi_camera,
            video_size=self.video_size,
        )

    def _get(self, idx):
        sample_idx = idx
        sample = None
        for attempt in range(self.max_padding_retry + 1):
            sample = self.lerobot_dataset[sample_idx]

            if not self.skip_padding_as_possible:
                break

            action_is_pad = sample["action_is_pad"]
            image_is_pad = sample["image_is_pad"]
            proprio_is_pad = sample["proprio_is_pad"]
            has_pad = False
            if bool(action_is_pad.any().item()):
                has_pad = True
            if bool(image_is_pad.any().item()):
                has_pad = True
            if bool(proprio_is_pad.any().item()):
                has_pad = True

            if not has_pad or attempt >= self.max_padding_retry:
                break

            sample_idx = np.random.randint(len(self.lerobot_dataset))
        
        actual_sample_idx = int(sample.get("idx", sample_idx))
        image_is_pad = sample["image_is_pad"]
        lawam_cache_identity = None
        lawam_teacher_latent = None
        if self.lawam_cache_mode != "disabled":
            lawam_cache_identity = self._lawam_cache_identity(sample, actual_sample_idx)
            if self.lawam_cache_mode == "offline_cache":
                lawam_teacher_latent = load_lawam_cache(
                    self.lawam_offline_cache,
                    lawam_cache_identity,
                    manifest=self.lawam_cache_manifest,
                )

        video = sample["pixel_values"]  # [T, C, H, W] or [num_cameras, T, C, H, W]
        num_cameras = 1
        if video.ndim == 5:
            video = video[:, self.video_sample_indices, :, :, :] # [num_cameras, T_video, C, H, W]
            num_cameras, T_video, C, H, W = video.shape
        else:
            assert video.ndim == 4, f"Expected video to have shape [T, C, H, W], but got {video.shape}"
            video = video[self.video_sample_indices, :, :, :] # [T_video, C, H, W]
            T_video, C, H, W = video.shape
        image_is_pad = image_is_pad[self.video_sample_indices]

        cdlam_teacher_video = None
        cdlam_teacher_z_mu = None
        if self.cdlam_teacher_mode == "online":
            sidecar = sample.get("cdlam_teacher_video", None)
            if sidecar is None:
                raise ValueError(
                    "CD-LAM online mode requires the raw-image processor sidecar "
                    "`sample['cdlam_teacher_video']`."
                )
            expected_sidecar = (self.num_frames, 3, 240, 320)
            if sidecar.dtype != torch.uint8 or tuple(sidecar.shape) != expected_sidecar:
                raise ValueError(
                    "CD-LAM processor sidecar must be uint8 [T,3,240,320], "
                    f"got dtype={sidecar.dtype}, shape={tuple(sidecar.shape)}."
                )
            sampled = sidecar[self.video_sample_indices]
            cdlam_teacher_video = sampled.permute(1, 0, 2, 3).contiguous()
        elif self.cdlam_teacher_mode == "offline_cache":
            identity = self._cdlam_cache_identity(sample, actual_sample_idx)
            cdlam_teacher_z_mu = load_cdlam_cache(self.cdlam_offline_z_cache, identity)

        video = video.view(num_cameras, T_video, C, H, W)  # [num_cameras, T_video, C, H, W]
        lawam_teacher_video = None
        if self.return_lawam_teacher_video:
            if self.lawam_main_camera_index >= num_cameras:
                raise ValueError(
                    "Configured LaWAM camera index is outside the returned camera tensor: "
                    f"index={self.lawam_main_camera_index}, num_cameras={num_cameras}."
                )
            lawam_teacher_video = self._prepare_dila_teacher_video(
                video[self.lawam_main_camera_index]
            )
        dila_teacher_video = None
        if self.return_dila_teacher_video:
            if self.dila_main_camera_index >= num_cameras:
                raise ValueError(
                    "Configured DiLA main-camera index is outside returned camera tensor: "
                    f"index={self.dila_main_camera_index}, num_cameras={num_cameras}."
                )
            dila_teacher_video = self._prepare_dila_teacher_video(
                video[self.dila_main_camera_index]
            )
        if self.concat_multi_camera == "robotwin":
            if num_cameras != 3:
                raise ValueError(
                    f"`concat_multi_camera='robotwin'` requires exactly 3 cameras, got {num_cameras}"
                )
            cam_top = transforms_F.resize(
                video[0],
                size=[256, 320],
                interpolation=transforms_F.InterpolationMode.BILINEAR,
                antialias=True,
            )  # [T_video, C, 256, 320]
            cam_left = transforms_F.resize(
                video[1],
                size=[128, 160],
                interpolation=transforms_F.InterpolationMode.BILINEAR,
                antialias=True,
            )  # [T_video, C, 128, 160]
            cam_right = transforms_F.resize(
                video[2],
                size=[128, 160],
                interpolation=transforms_F.InterpolationMode.BILINEAR,
                antialias=True,
            )  # [T_video, C, 128, 160]
            bottom = torch.cat([cam_left, cam_right], dim=-1)  # [T_video, C, 128, 320]
            video = torch.cat([cam_top, bottom], dim=-2)  # [T_video, C, 384, 320]
        elif num_cameras > 1:
            if self.concat_multi_camera == "horizontal":
                video = torch.cat([video[i] for i in range(num_cameras)], dim=-1)  # [T_video, C, H, num_cameras*W]
            elif self.concat_multi_camera == "vertical":
                video = torch.cat([video[i] for i in range(num_cameras)], dim=-2)  # [T_video, C, num_cameras*H, W]
            else:
                raise ValueError(
                    f"Invalid concat_multi_camera: {self.concat_multi_camera}. "
                    "Expected one of: horizontal, vertical, robotwin."
                )
        else:
            video = video.squeeze(0)  # [T_video, C, H, W]

        # final resize and normalization
        video = self.resize_transform(video)
        video = self.crop_transform(video)
        video = self.normalize_transform(video)  # [T_video, C, H, W]

        video = video.permute(1, 0, 2, 3) # [C, T_video, H, W], range [-1, 1]

        # Proxy (from lerobot): 
        #   action: [num_frames-1, action_dim] # start from t0, except the last frame
        #   proprio: [num_frames, proprio_dim] # start from t0 to the last frame, aligned with video frames
        action = sample["action"] # [T-1, action_dim]
        proprio = sample["proprio"][:-1, :] # [T-1, state_dim]， to align with action
        if video.shape[1] <= 1:
            raise ValueError(f"`video` must have at least 2 frames, got shape {tuple(video.shape)}")
        if action.shape[0] % (video.shape[1] - 1) != 0:
            raise ValueError(
                f"`action` horizon must be divisible by `video` transitions, got {action.shape[0]} and {video.shape[1] - 1}"
            )

        task = sample["instruction"]
        
        # FIXME
        if self.override_instruction is not None:
            task = self.override_instruction
        instruction = DEFAULT_PROMPT.format(task=task)

        context, semantic_context_mask = self._get_cached_text_context(instruction)
        # NOTE: to keep consistent with wan2.2's behavior
        context[~semantic_context_mask] = 0.0
        context_mask = torch.ones_like(semantic_context_mask)
        
        data = {
            "video": video,
            "action": action,
            "proprio": proprio,
            "prompt": instruction,
            "context": context,
            "context_mask": context_mask,
            "semantic_context_mask": semantic_context_mask,
            "image_is_pad": image_is_pad,
            "action_is_pad": sample["action_is_pad"],
            "proprio_is_pad": sample["proprio_is_pad"],
        }
        if self.lawam_cache_mode == "identity_only":
            data["lawam_cache_identity"] = lawam_cache_identity
        if lawam_teacher_video is not None:
            data["lawam_teacher_video"] = lawam_teacher_video
        if lawam_teacher_latent is not None:
            data["lawam_teacher_latent"] = lawam_teacher_latent
        if dila_teacher_video is not None:
            data["dila_teacher_video"] = dila_teacher_video
        if cdlam_teacher_video is not None:
            data["cdlam_teacher_video"] = cdlam_teacher_video
            if self.cdlam_stage1_sha256:
                data["cdlam_cache_identity"] = self._cdlam_cache_identity(
                    sample, actual_sample_idx
                )
        if cdlam_teacher_z_mu is not None:
            data["cdlam_teacher_z_mu"] = cdlam_teacher_z_mu
        dynamics_geometry = self._load_dynamics_geometry_cache(actual_sample_idx)
        if dynamics_geometry is not None:
            data.update(dynamics_geometry)
        return data

    def _get_cached_text_context(self, prompt: str):
        if self.text_embedding_cache_dir is None:
            raise ValueError("text_embedding_cache_dir is not set.")
        cache_dir = self.text_embedding_cache_dir
        os.makedirs(cache_dir, exist_ok=True)
        hashed = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
        cache_path = os.path.join(
            cache_dir,
            f"{hashed}.t5_len{self.context_len}.{self.text_cache_encoder_id}.pt",
        )
        if not os.path.exists(cache_path):
            raise FileNotFoundError(
                f"Missing text embedding cache: {cache_path}. "
                "Run scripts/precompute_text_embeds.py first."
            )
        payload = torch.load(cache_path, map_location="cpu")
        context = payload["context"]
        context_mask = payload["mask"].bool()
        if context.ndim != 2:
            raise ValueError(
                f"Cached `context` must be 2D [L, D], got shape {tuple(context.shape)} in {cache_path}"
            )
        if context_mask.ndim != 1:
            raise ValueError(
                f"Cached `mask` must be 1D [L], got shape {tuple(context_mask.shape)} in {cache_path}"
            )
        if context.shape[0] != self.context_len:
            raise ValueError(
                f"Cached context_len mismatch: expected {self.context_len}, got {context.shape[0]} in {cache_path}"
            )
        if context_mask.shape[0] != self.context_len:
            raise ValueError(
                f"Cached mask_len mismatch: expected {self.context_len}, got {context_mask.shape[0]} in {cache_path}"
            )

        return context, context_mask

    def __getitem__(self, idx):
        try:
            data = self._get(idx)
        except Exception as e:
            if self.cdlam_teacher_mode != "disabled" or self.lawam_cache_mode != "disabled":
                raise
            print(f"Error processing sample idx {idx}: {e}. Returning a random sample instead.")
            # trace back
            print(traceback.format_exc())
            random_idx = np.random.randint(len(self))
            data = self._get(random_idx)
        return data
