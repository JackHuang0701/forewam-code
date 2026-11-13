import logging
import os
import inspect
from pathlib import Path

import torch
from hydra.utils import instantiate
from omegaconf import DictConfig
from PIL import Image
import numpy as np
from einops import repeat
from omegaconf import OmegaConf

from .trainer import Wan22Trainer
from .utils.logging_config import get_logger, setup_logging
from .utils.pytorch_utils import set_global_seed
from .utils.video_io import save_mp4
from .utils import misc

logger = get_logger(__name__)


def _normalize_mixed_precision(mixed_precision: str) -> str:
    if not isinstance(mixed_precision, str):
        raise ValueError(f"`mixed_precision` must be str, got {type(mixed_precision)}")
    key = mixed_precision.strip().lower()
    if key not in {"no", "fp16", "bf16"}:
        raise ValueError(
            f"Unsupported mixed_precision: {mixed_precision}. "
            "Expected one of: ['no', 'fp16', 'bf16']."
        )
    return key


def _mixed_precision_to_model_dtype(mixed_precision: str) -> torch.dtype:
    precision = _normalize_mixed_precision(mixed_precision)
    if precision == "no":
        return torch.float32
    if precision == "fp16":
        return torch.float16
    return torch.bfloat16


def create_wan22_model(
    model_id: str,
    tokenizer_model_id: str,
    dit_config,
    tokenizer_max_len: int = 512,
    train_shift: float = 5.0,
    infer_shift: float = 5.0,
    num_train_timesteps: int = 1000,
    redirect_common_files: bool = True,
    model_dtype: torch.dtype = torch.bfloat16,
    device: str = "cuda",
):
    from .models.wan22.wan22 import Wan22Core

    if isinstance(dit_config, DictConfig):
        dit_config = OmegaConf.to_container(dit_config, resolve=True)
    if not isinstance(dit_config, dict):
        raise ValueError(f"`dit_config` must resolve to a dict, got {type(dit_config)}")

    return Wan22Core.from_wan22_pretrained(
        device=device,
        torch_dtype=model_dtype,
        model_id=model_id,
        tokenizer_model_id=tokenizer_model_id,
        tokenizer_max_len=int(tokenizer_max_len),
        redirect_common_files=bool(redirect_common_files),
        dit_config=dit_config,
        train_shift=float(train_shift),
        infer_shift=float(infer_shift),
        num_train_timesteps=int(num_train_timesteps),
    )


def create_fastwam(
    model_id: str,
    tokenizer_model_id: str,
    video_dit_config,
    model_family: str | None = "wan22_ti2v_5b",
    compact_slicing=None,
    tokenizer_max_len: int = 512,
    load_text_encoder: bool = True,
    proprio_dim: int | None = None,
    action_dit_config=None,
    action_dit_pretrained_path: str | None = None,
    skip_dit_load_from_pretrain: bool = False,
    skip_action_dit_load_from_pretrain: bool | None = None,
    video_scheduler=None,
    action_scheduler=None,
    loss=None,
    registers=None,
    trainable=None,
    mot_checkpoint_mixed_attn: bool = True,
    stopgrad_video_kv_for_action: bool = False,
    redirect_common_files: bool = True,
    model_dtype: torch.dtype = torch.bfloat16,
    device: str = "cuda",
    readability_geo_align=None,
    lam_distill=None,
    semantic_lam_moe=None,
    dynamics_teacher=None,
    cdlam_distill=None,
    dila_distill=None,
    action_reads_future_video_kv: bool = False,
    future_video_kv_sigma: float = 1.0,
    action_video_layer_indices=None,
):
    from .models.wan22.fastwam import FastWAM

    if isinstance(video_dit_config, DictConfig):
        video_dit_config = OmegaConf.to_container(video_dit_config, resolve=True)
    if not isinstance(video_dit_config, dict):
        raise ValueError(f"`video_dit_config` must resolve to a dict, got {type(video_dit_config)}")

    if isinstance(compact_slicing, DictConfig):
        compact_slicing = OmegaConf.to_container(compact_slicing, resolve=True)
    if compact_slicing is None:
        compact_slicing = {}
    if not isinstance(compact_slicing, dict):
        raise ValueError(f"`compact_slicing` must resolve to a dict, got {type(compact_slicing)}")

    if isinstance(action_dit_config, DictConfig):
        action_dit_config = OmegaConf.to_container(action_dit_config, resolve=True)
    if action_dit_config is None:
        action_dit_config = {}
    if not isinstance(action_dit_config, dict):
        raise ValueError(f"`action_dit_config` must resolve to a dict, got {type(action_dit_config)}")
    if isinstance(action_video_layer_indices, DictConfig):
        action_video_layer_indices = OmegaConf.to_container(
            action_video_layer_indices, resolve=True
        )
    if action_video_layer_indices is not None:
        action_video_layer_indices = [int(index) for index in action_video_layer_indices]

    if isinstance(video_scheduler, DictConfig):
        video_scheduler = OmegaConf.to_container(video_scheduler, resolve=True)
    if video_scheduler is None:
        video_scheduler = {}
    if not isinstance(video_scheduler, dict):
        raise ValueError(f"`video_scheduler` must be dict-like, got {type(video_scheduler)}")

    if isinstance(action_scheduler, DictConfig):
        action_scheduler = OmegaConf.to_container(action_scheduler, resolve=True)
    if action_scheduler is None:
        raise ValueError("`action_scheduler` is required for FastWAM.")
    if not isinstance(action_scheduler, dict):
        raise ValueError(f"`action_scheduler` must be dict-like, got {type(action_scheduler)}")
    required_action_scheduler_keys = {"train_shift", "infer_shift", "num_train_timesteps"}
    missing_keys = required_action_scheduler_keys - set(action_scheduler.keys())
    if missing_keys:
        raise ValueError(
            f"`action_scheduler` missing required keys: {sorted(missing_keys)}. "
            "Expected keys: train_shift, infer_shift, num_train_timesteps."
        )

    if isinstance(loss, DictConfig):
        loss = OmegaConf.to_container(loss, resolve=True)
    if loss is None:
        loss = {}
    if not isinstance(loss, dict):
        raise ValueError(f"`loss` must be dict-like, got {type(loss)}")

    if isinstance(registers, DictConfig):
        registers = OmegaConf.to_container(registers, resolve=True)
    if registers is None:
        registers = {}
    if not isinstance(registers, dict):
        raise ValueError(f"`registers` must be dict-like, got {type(registers)}")
    dynamics_placement = str(registers.get("dynamics_placement", "video")).strip().lower()
    if dynamics_placement not in {"video", "action"}:
        raise ValueError(
            "`registers.dynamics_placement` must be 'video' or 'action', "
            f"got {dynamics_placement!r}."
        )
    detach_video_kv_for_dynamics = registers.get("detach_video_kv_for_dynamics", None)
    if dynamics_placement == "video":
        if detach_video_kv_for_dynamics is not None:
            raise ValueError(
                "`detach_video_kv_for_dynamics` must be omitted/null for video placement."
            )
    else:
        if detach_video_kv_for_dynamics is None:
            detach_video_kv_for_dynamics = True
        if not isinstance(detach_video_kv_for_dynamics, bool):
            raise ValueError(
                "`detach_video_kv_for_dynamics` must be a bool for action placement."
            )
        if str(model_family or "").strip().lower() != "wan21_t2v_1_3b":
            raise ValueError(
                "Action-side dynamics placement requires `model_family=wan21_t2v_1_3b`."
            )
        if int(video_dit_config.get("hidden_dim", -1)) != 1536:
            raise ValueError("Action-side WAN2.1 requires `video_dit_config.hidden_dim=1536`.")
        if int(action_dit_config.get("hidden_dim", -1)) != 1024:
            raise ValueError("Action-side WAN2.1 requires `action_dit_config.hidden_dim=1024`.")

    if isinstance(readability_geo_align, DictConfig):
        readability_geo_align = OmegaConf.to_container(readability_geo_align, resolve=True)
    if readability_geo_align is not None and not isinstance(readability_geo_align, dict):
        raise ValueError(f"`readability_geo_align` must be dict-like, got {type(readability_geo_align)}")

    if isinstance(lam_distill, DictConfig):
        lam_distill = OmegaConf.to_container(lam_distill, resolve=True)
    if lam_distill is not None and not isinstance(lam_distill, dict):
        raise ValueError(f"`lam_distill` must be dict-like, got {type(lam_distill)}")
    if isinstance(semantic_lam_moe, DictConfig):
        semantic_lam_moe = OmegaConf.to_container(semantic_lam_moe, resolve=True)
    if semantic_lam_moe is not None and not isinstance(semantic_lam_moe, dict):
        raise ValueError(f"`semantic_lam_moe` must be dict-like, got {type(semantic_lam_moe)}")
    if isinstance(dynamics_teacher, DictConfig):
        dynamics_teacher = OmegaConf.to_container(dynamics_teacher, resolve=True)
    if dynamics_teacher is None:
        dynamics_teacher = {"type": "lawam"}
    if not isinstance(dynamics_teacher, dict):
        raise ValueError(f"`dynamics_teacher` must be dict-like, got {type(dynamics_teacher)}")
    dynamics_teacher_type = str(dynamics_teacher.get("type", "lawam")).strip().lower()
    if dynamics_teacher_type not in {"lawam", "dila", "cdlam"}:
        raise ValueError(
            "`model.dynamics_teacher.type` must be one of ['lawam', 'dila', 'cdlam'], "
            f"got {dynamics_teacher_type!r}."
        )
    if isinstance(cdlam_distill, DictConfig):
        cdlam_distill = OmegaConf.to_container(cdlam_distill, resolve=True)
    if cdlam_distill is not None and not isinstance(cdlam_distill, dict):
        raise ValueError(f"`cdlam_distill` must be dict-like, got {type(cdlam_distill)}")
    if isinstance(dila_distill, DictConfig):
        dila_distill = OmegaConf.to_container(dila_distill, resolve=True)
    if dila_distill is not None and not isinstance(dila_distill, dict):
        raise ValueError(f"`dila_distill` must be dict-like, got {type(dila_distill)}")
    loss_lambda_dynamics_lam_distill = float(loss.get("lambda_dynamics_lam_distill", 0.0))
    loss_lambda_dynamics_dila_distill = float(loss.get("lambda_dynamics_dila_distill", 0.0))
    loss_lambda_dynamics_cdlam_distill = float(loss.get("lambda_dynamics_cdlam_distill", 0.0))
    if sum(
        weight > 0.0
        for weight in (
            loss_lambda_dynamics_lam_distill,
            loss_lambda_dynamics_dila_distill,
            loss_lambda_dynamics_cdlam_distill,
        )
    ) > 1:
        raise ValueError(
            "LaWAM, DiLA, and CD-LAM dynamics distillation losses cannot be enabled "
            "in the same run."
        )
    if loss_lambda_dynamics_lam_distill > 0.0:
        if dynamics_teacher_type != "lawam":
            raise ValueError(
                "`loss.lambda_dynamics_lam_distill > 0` requires "
                "`model.dynamics_teacher.type=lawam`."
            )
        lam_distill_cfg = lam_distill or {}
        teacher_mode = str(lam_distill_cfg.get("teacher_mode", "online")).strip().lower()
        if teacher_mode not in {"online", "offline_cache"}:
            raise ValueError(
                "`model.lam_distill.teacher_mode` must be 'online' or 'offline_cache'."
            )
        if teacher_mode == "online":
            for key in ("lam_ckpt_path", "lam_yaml_path"):
                if not lam_distill_cfg.get(key):
                    raise ValueError(
                        "LaWAM online mode requires "
                        f"`model.lam_distill.{key}`."
                    )
    if loss_lambda_dynamics_dila_distill > 0.0:
        if dynamics_teacher_type != "dila":
            raise ValueError(
                "`loss.lambda_dynamics_dila_distill > 0` requires "
                "`model.dynamics_teacher.type=dila`."
            )
        dila_distill_cfg = dila_distill or {}
        for key in ("dila_root", "dila_ckpt_path", "dila_config_path"):
            if not dila_distill_cfg.get(key):
                raise ValueError(
                    "`loss.lambda_dynamics_dila_distill > 0` requires "
                    f"`model.dila_distill.{key}`."
                )
    if loss_lambda_dynamics_cdlam_distill > 0.0:
        if dynamics_teacher_type != "cdlam":
            raise ValueError(
                "`loss.lambda_dynamics_cdlam_distill > 0` requires "
                "`model.dynamics_teacher.type=cdlam`."
            )
        cdlam_distill_cfg = cdlam_distill or {}
        teacher_mode = str(cdlam_distill_cfg.get("teacher_mode", "online")).strip().lower()
        if teacher_mode not in {"online", "offline_cache"}:
            raise ValueError(
                "`model.cdlam_distill.teacher_mode` must be 'online' or 'offline_cache'."
            )
        if teacher_mode == "online":
            for key in ("acwm_root", "stage1_checkpoint"):
                if not cdlam_distill_cfg.get(key):
                    raise ValueError(
                        "CD-LAM online mode requires "
                        f"`model.cdlam_distill.{key}`."
                    )

    return FastWAM.from_wan22_pretrained(
        device=device,
        torch_dtype=model_dtype,
        model_id=model_id,
        tokenizer_model_id=tokenizer_model_id,
        tokenizer_max_len=int(tokenizer_max_len),
        load_text_encoder=bool(load_text_encoder),
        proprio_dim=(None if proprio_dim is None else int(proprio_dim)),
        redirect_common_files=bool(redirect_common_files),
        video_dit_config=video_dit_config,
        compact_slicing=compact_slicing,
        action_dit_config=action_dit_config,
        action_dit_pretrained_path=action_dit_pretrained_path,
        skip_dit_load_from_pretrain=bool(skip_dit_load_from_pretrain),
        skip_action_dit_load_from_pretrain=skip_action_dit_load_from_pretrain,
        mot_checkpoint_mixed_attn=bool(mot_checkpoint_mixed_attn),
        stopgrad_video_kv_for_action=bool(stopgrad_video_kv_for_action),
        action_reads_future_video_kv=bool(action_reads_future_video_kv),
        future_video_kv_sigma=float(future_video_kv_sigma),
        action_video_layer_indices=action_video_layer_indices,
        dynamics_placement=dynamics_placement,
        detach_video_kv_for_dynamics=detach_video_kv_for_dynamics,
        model_family=model_family,
        video_train_shift=float(video_scheduler.get("train_shift", 5.0)),
        video_infer_shift=float(video_scheduler.get("infer_shift", 5.0)),
        video_num_train_timesteps=int(video_scheduler.get("num_train_timesteps", 1000)),
        action_train_shift=float(action_scheduler["train_shift"]),
        action_infer_shift=float(action_scheduler["infer_shift"]),
        action_num_train_timesteps=int(action_scheduler["num_train_timesteps"]),
        loss_lambda_video=float(loss.get("lambda_video", 1.0)),
        loss_lambda_action=float(loss.get("lambda_action", 1.0)),
        loss_lambda_dynamics_geometry=float(loss.get("lambda_dynamics_geometry", 0.0)),
        dynamics_geometry_loss_type=str(loss.get("dynamics_geometry_loss_type", "smooth_l1")),
        dynamics_geometry_dim=int(loss.get("dynamics_geometry_dim", 3)),
        loss_lambda_dynamics_lam_distill=loss_lambda_dynamics_lam_distill,
        dynamics_lam_distill_loss_type=str(loss.get("dynamics_lam_distill_loss_type", "mse")),
        dynamics_lam_distill_dim=int(loss.get("dynamics_lam_distill_dim", 32)),
        lam_distill=lam_distill,
        semantic_lam_moe=semantic_lam_moe,
        dynamics_teacher=dynamics_teacher,
        loss_lambda_dynamics_cdlam_distill=loss_lambda_dynamics_cdlam_distill,
        dynamics_cdlam_distill_loss_type=str(
            loss.get("dynamics_cdlam_distill_loss_type", "mse")
        ),
        cdlam_distill=cdlam_distill,
        loss_lambda_dynamics_dila_distill=loss_lambda_dynamics_dila_distill,
        dynamics_dila_distill_loss_type=str(loss.get("dynamics_dila_distill_loss_type", "cosine")),
        dynamics_dila_distill_dim=int(loss.get("dynamics_dila_distill_dim", 256)),
        dila_distill=dila_distill,
        registers=registers,
        readability_geo=readability_geo_align,
    )


def create_fastwam_dinov2_action_only(
    vision_model_id: str = "facebook/dinov2-with-registers-giant",
    load_vision_pretrained: bool = True,
    vision_attn_implementation: str | None = None,
    proprio_dim: int | None = None,
    action_dit_config=None,
    action_dit_pretrained_path: str | None = None,
    skip_action_dit_load_from_pretrain: bool = False,
    action_scheduler=None,
    loss=None,
    registers=None,
    trainable=None,
    mot_checkpoint_mixed_attn: bool = True,
    model_dtype: torch.dtype = torch.bfloat16,
    device: str = "cuda",
):
    del trainable
    from .models.wan22.dinov2_action_only import FastWAMDinoActionOnly

    if isinstance(action_dit_config, DictConfig):
        action_dit_config = OmegaConf.to_container(action_dit_config, resolve=True)
    if action_dit_config is None:
        raise ValueError("`action_dit_config` is required for DINOv2 action-only FastWAM.")
    if not isinstance(action_dit_config, dict):
        raise ValueError(f"`action_dit_config` must resolve to a dict, got {type(action_dit_config)}")

    if isinstance(action_scheduler, DictConfig):
        action_scheduler = OmegaConf.to_container(action_scheduler, resolve=True)
    if action_scheduler is None:
        raise ValueError("`action_scheduler` is required for DINOv2 action-only FastWAM.")
    if not isinstance(action_scheduler, dict):
        raise ValueError(f"`action_scheduler` must be dict-like, got {type(action_scheduler)}")
    required_action_scheduler_keys = {"train_shift", "infer_shift", "num_train_timesteps"}
    missing_keys = required_action_scheduler_keys - set(action_scheduler.keys())
    if missing_keys:
        raise ValueError(
            f"`action_scheduler` missing required keys: {sorted(missing_keys)}. "
            "Expected keys: train_shift, infer_shift, num_train_timesteps."
        )

    if isinstance(loss, DictConfig):
        loss = OmegaConf.to_container(loss, resolve=True)
    if loss is None:
        loss = {}
    if not isinstance(loss, dict):
        raise ValueError(f"`loss` must be dict-like, got {type(loss)}")

    if isinstance(registers, DictConfig):
        registers = OmegaConf.to_container(registers, resolve=True)
    if registers is None:
        registers = {}
    if not isinstance(registers, dict):
        raise ValueError(f"`registers` must be dict-like, got {type(registers)}")

    return FastWAMDinoActionOnly.from_pretrained(
        vision_model_id=vision_model_id,
        action_dit_config=action_dit_config,
        action_dit_pretrained_path=action_dit_pretrained_path,
        skip_action_dit_load_from_pretrain=bool(skip_action_dit_load_from_pretrain),
        load_vision_pretrained=bool(load_vision_pretrained),
        vision_attn_implementation=vision_attn_implementation,
        device=device,
        torch_dtype=model_dtype,
        proprio_dim=(None if proprio_dim is None else int(proprio_dim)),
        mot_checkpoint_mixed_attn=bool(mot_checkpoint_mixed_attn),
        registers=registers,
        action_train_shift=float(action_scheduler["train_shift"]),
        action_infer_shift=float(action_scheduler["infer_shift"]),
        action_num_train_timesteps=int(action_scheduler["num_train_timesteps"]),
        loss_lambda_action=float(loss.get("lambda_action", 1.0)),
    )


def create_fastwam_joint(
    model_id: str,
    tokenizer_model_id: str,
    video_dit_config,
    tokenizer_max_len: int = 512,
    load_text_encoder: bool = True,
    proprio_dim: int | None = None,
    action_dit_config=None,
    action_dit_pretrained_path: str | None = None,
    skip_dit_load_from_pretrain: bool = False,
    skip_action_dit_load_from_pretrain: bool | None = None,
    video_scheduler=None,
    action_scheduler=None,
    loss=None,
    mot_checkpoint_mixed_attn: bool = True,
    redirect_common_files: bool = True,
    model_dtype: torch.dtype = torch.bfloat16,
    device: str = "cuda",
):
    from .models.wan22.fastwam_joint import FastWAMJoint

    if isinstance(video_dit_config, DictConfig):
        video_dit_config = OmegaConf.to_container(video_dit_config, resolve=True)
    if not isinstance(video_dit_config, dict):
        raise ValueError(f"`video_dit_config` must resolve to a dict, got {type(video_dit_config)}")

    if isinstance(action_dit_config, DictConfig):
        action_dit_config = OmegaConf.to_container(action_dit_config, resolve=True)
    if action_dit_config is None:
        action_dit_config = {}
    if not isinstance(action_dit_config, dict):
        raise ValueError(f"`action_dit_config` must resolve to a dict, got {type(action_dit_config)}")

    if isinstance(video_scheduler, DictConfig):
        video_scheduler = OmegaConf.to_container(video_scheduler, resolve=True)
    if video_scheduler is None:
        video_scheduler = {}
    if not isinstance(video_scheduler, dict):
        raise ValueError(f"`video_scheduler` must be dict-like, got {type(video_scheduler)}")

    if isinstance(action_scheduler, DictConfig):
        action_scheduler = OmegaConf.to_container(action_scheduler, resolve=True)
    if action_scheduler is None:
        raise ValueError("`action_scheduler` is required for FastWAM.")
    if not isinstance(action_scheduler, dict):
        raise ValueError(f"`action_scheduler` must be dict-like, got {type(action_scheduler)}")
    required_action_scheduler_keys = {"train_shift", "infer_shift", "num_train_timesteps"}
    missing_keys = required_action_scheduler_keys - set(action_scheduler.keys())
    if missing_keys:
        raise ValueError(
            f"`action_scheduler` missing required keys: {sorted(missing_keys)}. "
            "Expected keys: train_shift, infer_shift, num_train_timesteps."
        )

    if isinstance(loss, DictConfig):
        loss = OmegaConf.to_container(loss, resolve=True)
    if loss is None:
        loss = {}
    if not isinstance(loss, dict):
        raise ValueError(f"`loss` must be dict-like, got {type(loss)}")

    return FastWAMJoint.from_wan22_pretrained(
        device=device,
        torch_dtype=model_dtype,
        model_id=model_id,
        tokenizer_model_id=tokenizer_model_id,
        tokenizer_max_len=int(tokenizer_max_len),
        load_text_encoder=bool(load_text_encoder),
        proprio_dim=(None if proprio_dim is None else int(proprio_dim)),
        redirect_common_files=bool(redirect_common_files),
        video_dit_config=video_dit_config,
        action_dit_config=action_dit_config,
        action_dit_pretrained_path=action_dit_pretrained_path,
        skip_dit_load_from_pretrain=bool(skip_dit_load_from_pretrain),
        skip_action_dit_load_from_pretrain=skip_action_dit_load_from_pretrain,
        mot_checkpoint_mixed_attn=bool(mot_checkpoint_mixed_attn),
        video_train_shift=float(video_scheduler.get("train_shift", 5.0)),
        video_infer_shift=float(video_scheduler.get("infer_shift", 5.0)),
        video_num_train_timesteps=int(video_scheduler.get("num_train_timesteps", 1000)),
        action_train_shift=float(action_scheduler["train_shift"]),
        action_infer_shift=float(action_scheduler["infer_shift"]),
        action_num_train_timesteps=int(action_scheduler["num_train_timesteps"]),
        loss_lambda_video=float(loss.get("lambda_video", 1.0)),
        loss_lambda_action=float(loss.get("lambda_action", 1.0)),
    )


def create_fastwam_idm(
    model_id: str,
    tokenizer_model_id: str,
    video_dit_config,
    tokenizer_max_len: int = 512,
    load_text_encoder: bool = True,
    proprio_dim: int | None = None,
    action_dit_config=None,
    action_dit_pretrained_path: str | None = None,
    skip_dit_load_from_pretrain: bool = False,
    skip_action_dit_load_from_pretrain: bool | None = None,
    video_scheduler=None,
    action_scheduler=None,
    loss=None,
    mot_checkpoint_mixed_attn: bool = True,
    redirect_common_files: bool = True,
    model_dtype: torch.dtype = torch.bfloat16,
    device: str = "cuda",
):
    from .models.wan22.fastwam_idm import (
        FastWAMIDM,
    )

    if isinstance(video_dit_config, DictConfig):
        video_dit_config = OmegaConf.to_container(video_dit_config, resolve=True)
    if not isinstance(video_dit_config, dict):
        raise ValueError(f"`video_dit_config` must resolve to a dict, got {type(video_dit_config)}")

    if isinstance(action_dit_config, DictConfig):
        action_dit_config = OmegaConf.to_container(action_dit_config, resolve=True)
    if action_dit_config is None:
        action_dit_config = {}
    if not isinstance(action_dit_config, dict):
        raise ValueError(f"`action_dit_config` must resolve to a dict, got {type(action_dit_config)}")

    if isinstance(video_scheduler, DictConfig):
        video_scheduler = OmegaConf.to_container(video_scheduler, resolve=True)
    if video_scheduler is None:
        video_scheduler = {}
    if not isinstance(video_scheduler, dict):
        raise ValueError(f"`video_scheduler` must be dict-like, got {type(video_scheduler)}")

    if isinstance(action_scheduler, DictConfig):
        action_scheduler = OmegaConf.to_container(action_scheduler, resolve=True)
    if action_scheduler is None:
        raise ValueError("`action_scheduler` is required for FastWAM.")
    if not isinstance(action_scheduler, dict):
        raise ValueError(f"`action_scheduler` must be dict-like, got {type(action_scheduler)}")
    required_action_scheduler_keys = {"train_shift", "infer_shift", "num_train_timesteps"}
    missing_keys = required_action_scheduler_keys - set(action_scheduler.keys())
    if missing_keys:
        raise ValueError(
            f"`action_scheduler` missing required keys: {sorted(missing_keys)}. "
            "Expected keys: train_shift, infer_shift, num_train_timesteps."
        )

    if isinstance(loss, DictConfig):
        loss = OmegaConf.to_container(loss, resolve=True)
    if loss is None:
        loss = {}
    if not isinstance(loss, dict):
        raise ValueError(f"`loss` must be dict-like, got {type(loss)}")

    return FastWAMIDM.from_wan22_pretrained(
        device=device,
        torch_dtype=model_dtype,
        model_id=model_id,
        tokenizer_model_id=tokenizer_model_id,
        tokenizer_max_len=int(tokenizer_max_len),
        load_text_encoder=bool(load_text_encoder),
        proprio_dim=(None if proprio_dim is None else int(proprio_dim)),
        redirect_common_files=bool(redirect_common_files),
        video_dit_config=video_dit_config,
        action_dit_config=action_dit_config,
        action_dit_pretrained_path=action_dit_pretrained_path,
        skip_dit_load_from_pretrain=bool(skip_dit_load_from_pretrain),
        skip_action_dit_load_from_pretrain=skip_action_dit_load_from_pretrain,
        mot_checkpoint_mixed_attn=bool(mot_checkpoint_mixed_attn),
        video_train_shift=float(video_scheduler.get("train_shift", 5.0)),
        video_infer_shift=float(video_scheduler.get("infer_shift", 5.0)),
        video_num_train_timesteps=int(video_scheduler.get("num_train_timesteps", 1000)),
        action_train_shift=float(action_scheduler["train_shift"]),
        action_infer_shift=float(action_scheduler["infer_shift"]),
        action_num_train_timesteps=int(action_scheduler["num_train_timesteps"]),
        loss_lambda_video=float(loss.get("lambda_video", 1.0)),
        loss_lambda_action=float(loss.get("lambda_action", 1.0)),
    )


def build_datasets(data_cfg: DictConfig):
    train_ds = instantiate(data_cfg.train)
    if data_cfg.get("val") is None:
        val_ds = train_ds
    else:
        train_stats_path = data_cfg.train.get("pretrained_norm_stats")
        default_stats_path = os.path.join(misc.get_work_dir(), "dataset_stats.json")
        val_stats_path = data_cfg.val.get("pretrained_norm_stats")
        pretrained_norm_stats = val_stats_path or train_stats_path or default_stats_path
        logger.info("Building val dataset with pretrained_norm_stats: %s", pretrained_norm_stats)
        val_ds = instantiate(data_cfg.val, pretrained_norm_stats=pretrained_norm_stats)
    return train_ds, val_ds


def _resolve_train_device() -> str:
    if not torch.cuda.is_available():
        return "cpu"
    device_count = torch.cuda.device_count()
    if device_count <= 1:
        torch.cuda.set_device(0)
        return "cuda:0"
    local_rank = int(
        os.environ.get(
            "LOCAL_RANK",
            os.environ.get("SLURM_LOCALID", os.environ.get("OMPI_COMM_WORLD_LOCAL_RANK", "0")),
        )
    )
    if local_rank < 0 or local_rank >= device_count:
        torch.cuda.set_device(0)
        return "cuda:0"
    # MACA/DeepSpeed keeps current_device at 0 unless we set it explicitly;
    # without this, all ranks allocate model weights on GPU0 before ZeRO setup.
    torch.cuda.set_device(local_rank)
    return f"cuda:{local_rank}"


def run_training(cfg: DictConfig):
    setup_logging(
        log_level=logging.INFO,
        is_main_process=torch.distributed.get_rank() == 0 if torch.distributed.is_initialized() else True,
    )
    misc.register_work_dir(cfg.output_dir)
    config_payload = OmegaConf.to_container(cfg, resolve=True)
    with open(Path(cfg.output_dir) / "config.yaml", "w") as f:
        OmegaConf.save(config_payload, f)

    model_device = _resolve_train_device()
    logger.info(
        "Resolved train device: device=%s local_rank=%s cuda_count=%d current_device=%s",
        model_device,
        os.environ.get("LOCAL_RANK", "0"),
        torch.cuda.device_count() if torch.cuda.is_available() else 0,
        torch.cuda.current_device() if torch.cuda.is_available() else "cpu",
    )
    mixed_precision = _normalize_mixed_precision(cfg.mixed_precision)
    model_dtype = _mixed_precision_to_model_dtype(mixed_precision)
    model = instantiate(cfg.model, model_dtype=model_dtype, device=model_device)
    # Model depth changes consume different construction RNG; reset before any dataset work.
    set_global_seed(int(cfg.seed))
    train_ds, val_ds = build_datasets(cfg.data)

    if bool(cfg.get("action_distill", False)):
        from .action_distill_trainer import ActionDistillTrainer

        trainer_cls = ActionDistillTrainer
    else:
        trainer_cls = Wan22Trainer

    trainer = trainer_cls(
        cfg=cfg,
        model=model,
        train_dataset=train_ds,
        val_dataset=val_ds,
    )
    trainer.train()

def run_inference(cfg: DictConfig):
    setup_logging(log_level=logging.INFO)
    inference_cfg = cfg.inference
    mixed_precision = _normalize_mixed_precision(cfg.mixed_precision)
    model_dtype = _mixed_precision_to_model_dtype(mixed_precision)

    model = instantiate(cfg.model, model_dtype=model_dtype, device=str(inference_cfg.device))
    checkpoint_path = inference_cfg.get("checkpoint_path")
    if checkpoint_path:
        ckpt = Path(checkpoint_path)
        if ckpt.exists():
            logger.info("Loading finetuned checkpoint: %s", checkpoint_path)
            model.load_checkpoint(checkpoint_path)
        else:
            logger.warning("Checkpoint not found, skipping load: %s", checkpoint_path)
    model.eval()
    
    def center_crop_resize(img: Image, width: int, height: int) -> Image.Image:
        src_w, src_h = img.size
        scale = max(width / src_w, height / src_h)
        resized = img.resize((round(src_w * scale), round(src_h * scale)), resample=Image.BILINEAR)
        rw, rh = resized.size
        left = max((rw - width) // 2, 0)
        top = max((rh - height) // 2, 0)
        return resized.crop((left, top, left + width, top + height))

    input_image = Image.open(str(inference_cfg.input_image_path)).convert("RGB")
    input_image = center_crop_resize(input_image, width=inference_cfg.width, height=inference_cfg.height)
    arr = np.array(input_image, dtype=np.float32)
    x = torch.from_numpy(arr)
    x = x.to(device=model.device, dtype=model.torch_dtype)
    x = x * (2.0 / 255.0) - 1.0
    x = repeat(x, "H W C -> B C H W", B=1)
    output_mp4 = str(inference_cfg.output_mp4)

    infer_kwargs = {
        "prompt": str(inference_cfg.prompt),
        "negative_prompt": str(inference_cfg.negative_prompt),
        "text_cfg_scale": float(inference_cfg.text_cfg_scale),
        "action_cfg_scale": float(inference_cfg.action_cfg_scale),
        "input_image": x,
        "num_frames": int(inference_cfg.num_frames),
        "num_inference_steps": int(inference_cfg.num_inference_steps),
        "sigma_shift": None if inference_cfg.get("sigma_shift") is None else float(inference_cfg.sigma_shift),
        "seed": int(inference_cfg.seed),
        "rand_device": str(inference_cfg.rand_device),
        "tiled": bool(inference_cfg.tiled),
    }

    infer_out = model.infer(**infer_kwargs)
    video = infer_out["video"]
    save_mp4(video, output_mp4, fps=15)
    logger.info("Saved inference video to %s", output_mp4)
    return output_mp4
