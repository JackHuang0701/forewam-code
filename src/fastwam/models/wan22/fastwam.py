import os
import sys
from dataclasses import dataclass
from numbers import Integral
from pathlib import Path
from typing import Any, Optional, Sequence, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from fastwam.analysis.cache_override import CacheOverrideInput, apply_slot_cache_overrides
from fastwam.teachers import CDLAMTeacherAdapter, DiLATeacherAdapter
from fastwam.teachers.lawam import (
    extract_lawam_latent_action,
    normalize_lawam_teacher_input_mode,
    prepare_lawam_teacher_video,
)
from fastwam.utils.logging_config import get_logger

from .action_dit import ActionDiT
from .helpers.loader import load_wan22_ti2v_5b_components
# d260614 / kv_intervention_wan22_libero_h1_probe
# Optional inference-only K/V intervention hook; default path is no-op.
from .kv_intervention_20260614 import apply_kv_intervention_20260614
from .mot import MoT, normalize_action_video_layer_indices
from .schedulers.scheduler_continuous import WanContinuousFlowMatchScheduler
from .semantic_lam_moe import SemanticResidualLAMoE

logger = get_logger(__name__)

FASTWAM_CHECKPOINT_FORMAT_VERSION = 4


@dataclass
class CachedActionPrediction:
    action: torch.Tensor
    dynamics_tokens: Optional[torch.Tensor]


class FastWAM(torch.nn.Module):
    """MoT world model with video/action experts."""

    _REGISTER_SLOT_ORDERS = ("CRDF", "CRFD")
    _DYNAMICS_PLACEMENTS = ("video", "action")

    @classmethod
    def _normalize_dynamics_placement(cls, placement: Any) -> str:
        normalized = "video" if placement is None else str(placement).strip().lower()
        if normalized not in cls._DYNAMICS_PLACEMENTS:
            raise ValueError(
                "`registers.dynamics_placement` must be one of "
                f"{list(cls._DYNAMICS_PLACEMENTS)}, got {placement!r}."
            )
        return normalized

    def architecture_contract(self) -> dict[str, Any]:
        video_num_layers = int(
            getattr(self.mot, "video_num_layers", len(getattr(self.video_expert, "blocks", ())))
        )
        action_num_layers = int(
            getattr(self.mot, "action_num_layers", len(getattr(self.action_expert, "blocks", ())))
        )
        mapping = getattr(self, "action_video_layer_indices", None)
        if mapping is None and video_num_layers == action_num_layers:
            mapping = tuple(range(video_num_layers))
        return {
            "video_num_layers": video_num_layers,
            "action_num_layers": action_num_layers,
            "action_video_layer_indices": list(mapping or ()),
            "register_slot_order": self._normalize_register_slot_order(
                getattr(self, "register_slot_order", "CRDF")
            ),
            "dynamics_placement": self._normalize_dynamics_placement(
                getattr(self, "dynamics_placement", "video")
            ),
        }

    def optimization_contract(self) -> Optional[dict[str, Any]]:
        if self._normalize_dynamics_placement(
            getattr(self, "dynamics_placement", "video")
        ) == "video":
            return None
        return {
            "detach_video_kv_for_dynamics": bool(self.detach_video_kv_for_dynamics),
        }

    @classmethod
    def _normalize_architecture_contract(
        cls,
        contract: Any,
        *,
        checkpoint_version: int = FASTWAM_CHECKPOINT_FORMAT_VERSION,
    ) -> dict[str, Any]:
        if not isinstance(contract, dict):
            raise ValueError("`architecture_contract` must be a dict.")
        required = {
            "video_num_layers",
            "action_num_layers",
            "action_video_layer_indices",
            "register_slot_order",
        }
        if checkpoint_version >= 4:
            required.add("dynamics_placement")
        missing = sorted(required - set(contract))
        if missing:
            raise ValueError(f"Architecture contract is incomplete: missing={missing}.")
        unexpected = sorted(set(contract) - required)
        if unexpected:
            raise ValueError(
                f"Architecture contract contains unsupported fields: {unexpected}."
            )
        video_num_layers = int(contract["video_num_layers"])
        action_num_layers = int(contract["action_num_layers"])
        mapping = normalize_action_video_layer_indices(
            contract["action_video_layer_indices"],
            video_num_layers=video_num_layers,
            action_num_layers=action_num_layers,
        )
        return {
            "video_num_layers": video_num_layers,
            "action_num_layers": action_num_layers,
            "action_video_layer_indices": list(mapping),
            "register_slot_order": cls._normalize_register_slot_order(
                contract["register_slot_order"]
            ),
            "dynamics_placement": cls._normalize_dynamics_placement(
                contract.get("dynamics_placement", "video")
            ),
        }

    def _validate_checkpoint_architecture(self, payload: dict[str, Any], path: str) -> int:
        version = int(payload.get("checkpoint_format_version", 1))
        if version > FASTWAM_CHECKPOINT_FORMAT_VERSION:
            raise ValueError(
                "Unsupported future FastWAM checkpoint format: "
                f"version={version}, supported<={FASTWAM_CHECKPOINT_FORMAT_VERSION}, path={path}"
            )
        contract = payload.get("architecture_contract")
        if version in (3, FASTWAM_CHECKPOINT_FORMAT_VERSION):
            if version == 3 and contract is None and not hasattr(self.mot, "video_num_layers"):
                logger.warning(
                    "Skipping v3 architecture validation for a minimal legacy test shell: %s",
                    path,
                )
                return version
            actual = self._normalize_architecture_contract(
                contract,
                checkpoint_version=version,
            )
            expected = self.architecture_contract()
            if version == 3 and expected["dynamics_placement"] != "video":
                raise ValueError(
                    "v3 checkpoints implicitly use video-side dynamics registers and cannot "
                    f"initialize action placement: path={path}"
                )
            if version == FASTWAM_CHECKPOINT_FORMAT_VERSION:
                top_level_placement = payload.get("dynamics_placement")
                if top_level_placement is None:
                    raise ValueError(
                        f"v4 checkpoint is missing top-level `dynamics_placement`: path={path}"
                    )
                top_level_placement = self._normalize_dynamics_placement(top_level_placement)
                if top_level_placement != actual["dynamics_placement"]:
                    raise ValueError(
                        "Checkpoint contains conflicting dynamics placement metadata: "
                        f"top-level={top_level_placement}, contract={actual['dynamics_placement']}, "
                        f"path={path}"
                    )
            if actual != expected:
                raise ValueError(
                    "Checkpoint architecture does not match the current model: "
                    f"checkpoint={actual}, current={expected}, path={path}"
                )
            return version

        expected = self.architecture_contract()
        if expected["dynamics_placement"] != "video":
            raise ValueError(
                "Legacy checkpoints cannot initialize action-side dynamics placement: "
                f"path={path}"
            )
        legacy_identity30 = (
            expected["video_num_layers"] == expected["action_num_layers"] == 30
            and expected["action_video_layer_indices"] == list(range(30))
        )
        if not legacy_identity30:
            raise ValueError(
                "Legacy checkpoints without the v3 architecture contract are only allowed "
                f"for 30/30 identity models: path={path}"
            )
        return version

    @classmethod
    def _normalize_register_slot_order(cls, order: Any) -> str:
        """Validate the physical order used for typed video slots."""
        normalized = str(order or "CRDF").strip().upper()
        if normalized not in cls._REGISTER_SLOT_ORDERS:
            raise ValueError(
                "`registers.slot_order` must be one of "
                f"{list(cls._REGISTER_SLOT_ORDERS)}, got {order!r}."
            )
        return normalized

    @classmethod
    def _resolve_register_slot_order(cls, register_cfg: dict[str, Any]) -> str:
        """Accept the canonical slot_order key and the early token_order alias."""
        has_slot = "slot_order" in register_cfg
        has_token = "token_order" in register_cfg
        if has_slot and has_token:
            slot_order = cls._normalize_register_slot_order(register_cfg["slot_order"])
            token_order = cls._normalize_register_slot_order(register_cfg["token_order"])
            if slot_order != token_order:
                raise ValueError(
                    "`registers.slot_order` and deprecated `registers.token_order` must match."
                )
            return slot_order
        return cls._normalize_register_slot_order(
            register_cfg.get("slot_order", register_cfg.get("token_order", "CRDF"))
        )

    @classmethod
    def _register_slot_slices(
        cls, register_layout: dict[str, Any]
    ) -> dict[str, slice]:
        """Return contiguous slices for the physical typed-token order."""
        order = cls._normalize_register_slot_order(register_layout.get("slot_order", "CRDF"))
        offset = 0
        slices: dict[str, slice] = {}
        for slot in order:
            length = int(register_layout[f"{slot.lower()}_len"])
            if length < 0:
                raise ValueError(
                    "Register layout lengths must be non-negative: "
                    f"slot={slot}, length={length}, lengths={register_layout}."
                )
            slices[slot] = slice(offset, offset + length)
            offset += length
        expected_len = sum(int(register_layout[f"{slot.lower()}_len"]) for slot in "CRDF")
        if offset != expected_len:
            raise ValueError(
                "Register layout lengths do not match physical slot order: "
                f"order={order}, lengths={register_layout}."
            )
        return slices

    @classmethod
    def _spatial_trace_video_seq_len(
        cls,
        register_layout: Optional[dict[str, Any]],
        video_seq_len: int,
    ) -> int:
        """Return the contiguous spatial prefix used by attention heatmaps."""
        video_seq_len = int(video_seq_len)
        if register_layout is None:
            return video_seq_len
        order = cls._normalize_register_slot_order(
            register_layout.get("slot_order", "CRDF")
        )
        if order == "CRFD":
            trace_len = int(
                register_layout.get(
                    "original_video_seq_len",
                    int(register_layout["c_len"]) + int(register_layout["f_len"]),
                )
            )
        else:
            trace_len = int(register_layout["c_len"])
        if trace_len <= 0 or trace_len > video_seq_len:
            raise ValueError(
                "Spatial trace length must be in (0, video_seq_len], "
                f"got {trace_len} with video_seq_len={video_seq_len} and "
                f"register_layout={register_layout}."
            )
        return trace_len

    def __init__(
        self,
        video_expert,
        action_expert: ActionDiT,
        mot: MoT,
        vae,
        text_encoder=None,
        tokenizer=None,
        text_dim: Optional[int] = None,
        proprio_dim: Optional[int] = None,
        device: str = "cpu",
        torch_dtype: torch.dtype = torch.float32,
        video_train_shift: float = 5.0,
        video_infer_shift: float = 5.0,
        video_num_train_timesteps: int = 1000,
        action_train_shift: float = 5.0,
        action_infer_shift: float = 5.0,
        action_num_train_timesteps: int = 1000,
        loss_lambda_video: float = 1.0,
        loss_lambda_action: float = 1.0,
        loss_lambda_dynamics_geometry: float = 0.0,
        dynamics_geometry_loss_type: str = "smooth_l1",
        dynamics_geometry_dim: int = 3,
        loss_lambda_dynamics_lam_distill: float = 0.0,
        dynamics_lam_distill_loss_type: str = "mse",
        dynamics_lam_distill_dim: int = 32,
        lam_distill: Optional[dict[str, Any]] = None,
        semantic_lam_moe: Optional[dict[str, Any]] = None,
        dynamics_teacher: Optional[dict[str, Any]] = None,
        loss_lambda_dynamics_cdlam_distill: float = 0.0,
        dynamics_cdlam_distill_loss_type: str = "mse",
        cdlam_distill: Optional[dict[str, Any]] = None,
        loss_lambda_dynamics_dila_distill: float = 0.0,
        dynamics_dila_distill_loss_type: str = "cosine",
        dynamics_dila_distill_dim: int = 256,
        dila_distill: Optional[dict[str, Any]] = None,
        stopgrad_video_kv_for_action: bool = False,
        loss_lambda_readability_geo: float = 0.0,
        readability_geo_proj_dim: int = 512,
        vggt_aggregator_path: Optional[str] = None,
        mot_intermediate_layer: int = 4,   # 0-based layer index; 4 → layer 5 output
        vggt_intermediate_layer: int = 11, # index into agg_tokens_list; layer 11 of VGGT
        vggt_inject_as_readability: bool = False,  # ablation: replace R tokens with VGGT features
        action_reads_future_video_kv: bool = False,
        future_video_kv_sigma: float = 1.0,
        register_slot_order: str = "CRDF",
        action_video_layer_indices: Optional[Sequence[int]] = None,
        dynamics_placement: str = "video",
        detach_video_kv_for_dynamics: Optional[bool] = None,
        model_family: Optional[str] = None,
    ):
        super().__init__()
        self.checkpoint_format_version = FASTWAM_CHECKPOINT_FORMAT_VERSION
        self.video_expert = video_expert
        self.action_expert = action_expert
        self.mot = mot
        # Keep trainer compatibility: optimizer and freeze logic use `model.dit`.
        self.dit = self.mot
        self.dynamics_placement = self._normalize_dynamics_placement(dynamics_placement)
        mot_placement = self._normalize_dynamics_placement(
            getattr(self.mot, "dynamics_placement", "video")
        )
        if mot_placement != self.dynamics_placement:
            raise ValueError(
                "FastWAM and MoT must use the same dynamics placement: "
                f"model={self.dynamics_placement}, mot={mot_placement}."
            )
        self.model_family = None if model_family is None else str(model_family).strip().lower()
        if self.dynamics_placement == "video":
            if detach_video_kv_for_dynamics is not None:
                raise ValueError(
                    "`detach_video_kv_for_dynamics` must be omitted/null for video placement."
                )
            self.detach_video_kv_for_dynamics = None
        else:
            if detach_video_kv_for_dynamics is None:
                detach_video_kv_for_dynamics = True
            if not isinstance(detach_video_kv_for_dynamics, bool):
                raise ValueError(
                    "`detach_video_kv_for_dynamics` must be a bool for action placement."
                )
            self.detach_video_kv_for_dynamics = detach_video_kv_for_dynamics
        self.register_slot_order = self._normalize_register_slot_order(register_slot_order)
        self.action_reads_future_video_kv = bool(action_reads_future_video_kv)
        self.future_video_kv_sigma = float(future_video_kv_sigma)
        if self.dynamics_placement == "action":
            if self.model_family != "wan21_t2v_1_3b":
                raise ValueError(
                    "Action-side dynamics placement requires `model_family=wan21_t2v_1_3b`."
                )
            if int(getattr(self.video_expert, "hidden_dim")) != 1536:
                raise ValueError("Action-side WAN2.1 requires Video hidden_dim=1536.")
            if int(getattr(self.action_expert, "hidden_dim")) != 1024:
                raise ValueError("Action-side WAN2.1 requires Action hidden_dim=1024.")
            if int(getattr(self.mot, "num_readability_registers", 0)) != 0:
                raise ValueError("Action-side dynamics placement requires `num_readability_tokens=0`.")
            if int(getattr(self.mot, "num_dynamics_registers", 0)) <= 0:
                raise ValueError("Action-side dynamics placement requires `num_dynamics_tokens > 0`.")
            if not self.action_reads_future_video_kv:
                raise ValueError("Action-side dynamics placement requires `action_reads_future_video_kv=true`.")
            if bool(stopgrad_video_kv_for_action):
                raise ValueError(
                    "Action-side dynamics placement requires `stopgrad_video_kv_for_action=false`."
                )
        if self.register_slot_order == "CRFD":
            if int(getattr(self.mot, "num_readability_registers", 0)) != 0:
                raise ValueError("`registers.slot_order=CRFD` requires `num_readability_tokens=0`.")
            if int(getattr(self.mot, "num_dynamics_registers", 0)) <= 0:
                raise ValueError("`registers.slot_order=CRFD` requires `num_dynamics_tokens > 0`.")
            if not self.action_reads_future_video_kv:
                raise ValueError("`registers.slot_order=CRFD` requires `action_reads_future_video_kv=true`.")
        if self.action_reads_future_video_kv and self.future_video_kv_sigma != 1.0:
            raise ValueError(
                "Single-forward future video K/V requires `future_video_kv_sigma=1.0`; "
                f"got {self.future_video_kv_sigma}."
            )
        if self.action_reads_future_video_kv and bool(
            getattr(self.video_expert, "action_conditioned", False)
        ):
            raise ValueError("Single-forward future video K/V requires `action_conditioned=false`.")
        if self.action_reads_future_video_kv and not bool(
            getattr(self.video_expert, "seperated_timestep", False)
        ):
            raise ValueError("Single-forward future video K/V requires `seperated_timestep=true`.")
        if self.action_reads_future_video_kv and str(
            getattr(self.video_expert, "video_attention_mask_mode", "")
        ) != "first_frame_causal":
            raise ValueError(
                "Single-forward future video K/V requires "
                "`video_attention_mask_mode='first_frame_causal'`."
            )
        video_num_layers = int(
            getattr(self.mot, "video_num_layers", len(getattr(self.video_expert, "blocks", ())))
        )
        action_num_layers = int(
            getattr(self.mot, "action_num_layers", len(getattr(self.action_expert, "blocks", ())))
        )
        self.action_video_layer_indices = normalize_action_video_layer_indices(
            action_video_layer_indices,
            video_num_layers=video_num_layers,
            action_num_layers=action_num_layers,
        )
        mot_mapping = getattr(self.mot, "action_video_layer_indices", None)
        if mot_mapping is not None and self.action_video_layer_indices != tuple(mot_mapping):
            raise ValueError("FastWAM and MoT must use the same `action_video_layer_indices`.")

        self.vae = vae
        self.text_encoder = text_encoder
        self.tokenizer = tokenizer
        if text_dim is None:
            if self.text_encoder is None:
                raise ValueError("`text_dim` is required when `text_encoder` is not loaded.")
            text_dim = int(self.text_encoder.dim)
        self.text_dim = int(text_dim)
        self.proprio_dim = None if proprio_dim is None else int(proprio_dim)
        if self.proprio_dim is not None:
            self.proprio_encoder = nn.Linear(self.proprio_dim, self.text_dim).to(torch_dtype)
        else:
            self.proprio_encoder = None

        self.train_video_scheduler = WanContinuousFlowMatchScheduler(
            num_train_timesteps=video_num_train_timesteps,
            shift=video_train_shift,
        )
        self.infer_video_scheduler = WanContinuousFlowMatchScheduler(
            num_train_timesteps=video_num_train_timesteps,
            shift=video_infer_shift,
        )
        self.train_action_scheduler = WanContinuousFlowMatchScheduler(
            num_train_timesteps=action_num_train_timesteps,
            shift=action_train_shift,
        )
        self.infer_action_scheduler = WanContinuousFlowMatchScheduler(
            num_train_timesteps=action_num_train_timesteps,
            shift=action_infer_shift,
        )
        # Optional aliases for consistency with Wan22Core naming.
        self.train_scheduler = self.train_video_scheduler
        self.infer_scheduler = self.infer_video_scheduler

        self.device = torch.device(device)
        self.torch_dtype = torch_dtype
        self.loss_lambda_video = float(loss_lambda_video)
        self.loss_lambda_action = float(loss_lambda_action)
        self.loss_lambda_dynamics_geometry = float(loss_lambda_dynamics_geometry)
        self.dynamics_geometry_loss_type = str(dynamics_geometry_loss_type).lower()
        if self.dynamics_geometry_loss_type != "smooth_l1":
            raise ValueError(
                "`dynamics_geometry_loss_type` must be 'smooth_l1', "
                f"got {dynamics_geometry_loss_type!r}."
            )
        self.dynamics_geometry_dim = int(dynamics_geometry_dim)
        if self.dynamics_geometry_dim <= 0:
            raise ValueError(f"`dynamics_geometry_dim` must be positive, got {self.dynamics_geometry_dim}.")
        self.dynamics_geometry_head = None
        if self.dynamics_placement == "action" and self.loss_lambda_dynamics_geometry > 0.0:
            raise ValueError("Action-side dynamics placement does not support geometry loss.")
        if self.loss_lambda_dynamics_geometry > 0.0:
            if int(getattr(self.mot, "num_dynamics_registers", 0)) <= 0:
                raise ValueError(
                    "`loss.lambda_dynamics_geometry > 0` requires typed dynamics registers "
                    "(`model.registers.enabled=true` and `num_dynamics_tokens > 0`)."
                )
            video_hidden_dim = int(getattr(self.video_expert, "hidden_dim"))
            self.dynamics_geometry_head = nn.Linear(video_hidden_dim, self.dynamics_geometry_dim).to(torch_dtype)
        self.stopgrad_video_kv_for_action = bool(stopgrad_video_kv_for_action)

        dynamics_teacher_cfg = dict(dynamics_teacher or {})
        self.dynamics_teacher_type = str(dynamics_teacher_cfg.get("type", "lawam")).strip().lower()
        if self.dynamics_teacher_type not in {"lawam", "dila", "cdlam"}:
            raise ValueError(
                "`model.dynamics_teacher.type` must be one of ['lawam', 'dila', 'cdlam'], "
                f"got {self.dynamics_teacher_type!r}."
            )
        lam_weight = float(loss_lambda_dynamics_lam_distill)
        dila_weight = float(loss_lambda_dynamics_dila_distill)
        cdlam_weight = float(loss_lambda_dynamics_cdlam_distill)
        enabled_teacher_losses = sum(weight > 0.0 for weight in (lam_weight, dila_weight, cdlam_weight))
        if enabled_teacher_losses > 1:
            raise ValueError(
                "LaWAM, DiLA, and CD-LAM dynamics distillation losses cannot be enabled "
                "in the same run."
            )
        if lam_weight > 0.0 and self.dynamics_teacher_type != "lawam":
            raise ValueError(
                "`loss.lambda_dynamics_lam_distill > 0` requires "
                "`model.dynamics_teacher.type=lawam`."
            )
        if dila_weight > 0.0 and self.dynamics_teacher_type != "dila":
            raise ValueError(
                "`loss.lambda_dynamics_dila_distill > 0` requires "
                "`model.dynamics_teacher.type=dila`."
            )
        if cdlam_weight > 0.0 and self.dynamics_teacher_type != "cdlam":
            raise ValueError(
                "`loss.lambda_dynamics_cdlam_distill > 0` requires "
                "`model.dynamics_teacher.type=cdlam`."
            )
        if (dila_weight > 0.0 or cdlam_weight > 0.0) and bool(
            getattr(self.video_expert, "action_conditioned", False)
        ):
            raise ValueError(
                "Privileged transition supervision requires `video_expert.action_conditioned=false`."
            )
        if self.dynamics_placement == "action" and dila_weight > 0.0:
            raise ValueError("Action-side dynamics placement supports LaWAM or CD-LAM supervision, not DiLA.")

        # -- Dynamics-register LAM latent-action distillation (D <-> frozen LAM LA) --
        self.loss_lambda_dynamics_lam_distill = lam_weight
        self.loss_lambda_dynamics_cdlam_distill = cdlam_weight
        self.dynamics_lam_distill_loss_type = str(dynamics_lam_distill_loss_type).lower()
        if self.dynamics_lam_distill_loss_type not in {"mse", "cosine"}:
            raise ValueError(
                "`dynamics_lam_distill_loss_type` must be one of ['mse', 'cosine'], "
                f"got {dynamics_lam_distill_loss_type!r}."
            )
        self.dynamics_lam_distill_dim = int(dynamics_lam_distill_dim)
        if self.dynamics_lam_distill_dim <= 0:
            raise ValueError(
                f"`dynamics_lam_distill_dim` must be positive, got {self.dynamics_lam_distill_dim}."
            )
        self.lam_distill_cfg = dict(lam_distill or {})
        self.lawam_teacher_mode = str(
            self.lam_distill_cfg.get("teacher_mode", "online")
        ).strip().lower()
        if self.lawam_teacher_mode not in {"online", "offline_cache"}:
            raise ValueError(
                "`model.lam_distill.teacher_mode` must be 'online' or 'offline_cache', "
                f"got {self.lawam_teacher_mode!r}."
            )
        default_lawam_input_mode = (
            "concat_multi_camera"
            if self.lawam_teacher_mode == "online"
            else "image_only"
        )
        self.lawam_teacher_input_mode = normalize_lawam_teacher_input_mode(
            self.lam_distill_cfg.get("teacher_input_mode", default_lawam_input_mode)
        )
        if (
            self.lawam_teacher_mode == "offline_cache"
            and self.lawam_teacher_input_mode != "image_only"
        ):
            raise ValueError(
                "LaWAM teacher input mode does not match teacher_mode: "
                f"teacher_mode={self.lawam_teacher_mode}, expected=image_only, "
                f"got={self.lawam_teacher_input_mode}."
            )
        self.semantic_lam_moe_config = SemanticResidualLAMoE.normalize_config(semantic_lam_moe)
        self.semantic_lam_moe_enabled = bool(self.semantic_lam_moe_config["enabled"])
        if self.semantic_lam_moe_enabled and self.dynamics_lam_distill_dim != 32:
            raise ValueError(
                "Semantic LA MoE currently requires `dynamics_lam_distill_dim=32`."
            )
        self.cdlam_distill_cfg = dict(cdlam_distill or {})
        self.cdlam_teacher_mode = str(
            self.cdlam_distill_cfg.get("teacher_mode", "online")
        ).strip().lower()
        if self.cdlam_teacher_mode not in {"online", "offline_cache"}:
            raise ValueError(
                "`model.cdlam_distill.teacher_mode` must be 'online' or 'offline_cache', "
                f"got {self.cdlam_teacher_mode!r}."
            )
        self.dynamics_cdlam_distill_loss_type = str(dynamics_cdlam_distill_loss_type).lower()
        if cdlam_weight > 0.0 and self.dynamics_cdlam_distill_loss_type != "mse":
            raise ValueError("`dynamics_cdlam_distill_loss_type` must be 'mse'.")
        if cdlam_weight > 0.0 and self.dynamics_lam_distill_dim != 32:
            raise ValueError("CD-LAM distillation requires `dynamics_lam_distill_dim=32`.")
        self.lam_teacher = None
        self.cdlam_teacher = None
        self.dynamics_lam_distill_head = None
        self.dynamics_lam_semantic_moe = None
        need_32d_head = lam_weight > 0.0 or cdlam_weight > 0.0 or self.semantic_lam_moe_enabled
        if need_32d_head:
            if int(getattr(self.mot, "num_dynamics_registers", 0)) <= 0:
                raise ValueError(
                    "32-D dynamics distillation requires typed dynamics registers "
                    "(`model.registers.enabled=true` and `num_dynamics_tokens > 0`)."
                )
            dynamics_hidden_dim = int(
                getattr(
                    self.video_expert if self.dynamics_placement == "video" else self.action_expert,
                    "hidden_dim",
                )
            )
            self.dynamics_lam_distill_head = nn.Linear(
                dynamics_hidden_dim,
                self.dynamics_lam_distill_dim,
            ).to(torch_dtype)
            if self.semantic_lam_moe_enabled:
                self.dynamics_lam_semantic_moe = SemanticResidualLAMoE(
                    dynamics_dim=dynamics_hidden_dim,
                    text_dim=self.text_dim,
                    latent_dim=self.dynamics_lam_distill_dim,
                    config=self.semantic_lam_moe_config,
                    torch_dtype=torch_dtype,
                )
        self._last_semantic_lam_moe_diagnostics = None
        if lam_weight > 0.0 and self.lawam_teacher_mode == "online":
            self._load_lam_teacher_for_distill(torch_dtype=torch_dtype)
        if cdlam_weight > 0.0:
            grouped_shape = (
                int(getattr(self.mot, "num_dynamics_registers", 0)),
                int(getattr(self.mot, "num_dynamics_groups", 0)),
                int(getattr(self.mot, "dynamics_tokens_per_group", 0)),
            )
            if grouped_shape != (16, 4, 4):
                raise ValueError(
                    "CD-LAM distillation requires 16 dynamics registers organized as "
                    f"4 groups x 4 tokens, got {grouped_shape}."
                )
            if self.cdlam_teacher_mode == "online":
                required = ("acwm_root", "stage1_checkpoint")
                missing = [key for key in required if not self.cdlam_distill_cfg.get(key)]
                if missing:
                    raise ValueError(
                        "CD-LAM online mode is missing required config values: "
                        f"{missing}."
                    )
                self.cdlam_teacher = CDLAMTeacherAdapter(
                    acwm_root=self.cdlam_distill_cfg["acwm_root"],
                    lam_init_checkpoint=self.cdlam_distill_cfg.get("lam_init_checkpoint"),
                    stage1_checkpoint=self.cdlam_distill_cfg["stage1_checkpoint"],
                    asset_manifest=self.cdlam_distill_cfg.get("asset_manifest"),
                    teacher_device=self.cdlam_distill_cfg.get("teacher_device", "cuda"),
                    teacher_dtype=self.cdlam_distill_cfg.get("teacher_dtype", "bf16"),
                    pair_batch_size=int(self.cdlam_distill_cfg.get("pair_batch_size", 8)),
                )

        # -- Grouped dynamics-register distillation from frozen DiLA transitions --
        self.loss_lambda_dynamics_dila_distill = dila_weight
        self.dynamics_dila_distill_loss_type = str(dynamics_dila_distill_loss_type).lower()
        if self.loss_lambda_dynamics_dila_distill > 0.0 and self.dynamics_dila_distill_loss_type != "cosine":
            raise ValueError(
                "`dynamics_dila_distill_loss_type` must be 'cosine', "
                f"got {dynamics_dila_distill_loss_type!r}."
            )
        self.dynamics_dila_distill_dim = int(dynamics_dila_distill_dim)
        if self.dynamics_dila_distill_dim <= 0:
            raise ValueError(
                f"`dynamics_dila_distill_dim` must be positive, got {self.dynamics_dila_distill_dim}."
            )
        self.dila_distill_cfg = dict(dila_distill or {})
        self.dila_teacher = None
        self.dynamics_dila_distill_head = None
        if self.loss_lambda_dynamics_dila_distill > 0.0:
            num_dynamics_tokens = int(getattr(self.mot, "num_dynamics_registers", 0))
            num_groups = int(getattr(self.mot, "num_dynamics_groups", 0))
            tokens_per_group = int(getattr(self.mot, "dynamics_tokens_per_group", 0))
            target_num_groups = int(self.dila_distill_cfg.get("target_num_groups", 4))
            if (num_dynamics_tokens, num_groups, tokens_per_group, target_num_groups) != (16, 4, 4, 4):
                raise ValueError(
                    "DiLA distillation requires 16 dynamics registers organized as 4 groups x 4 tokens "
                    "with `dila_distill.target_num_groups=4`; got "
                    f"D={num_dynamics_tokens}, groups={num_groups}, "
                    f"tokens_per_group={tokens_per_group}, target_groups={target_num_groups}."
                )
            for key in ("dila_root", "dila_ckpt_path", "dila_config_path"):
                if not self.dila_distill_cfg.get(key):
                    raise ValueError(
                        "`loss.lambda_dynamics_dila_distill > 0` requires "
                        f"`model.dila_distill.{key}`."
                    )
            video_hidden_dim = int(getattr(self.video_expert, "hidden_dim"))
            self.dynamics_dila_distill_head = nn.Linear(
                video_hidden_dim,
                self.dynamics_dila_distill_dim,
            ).to(torch_dtype)
            self.dila_teacher = DiLATeacherAdapter(
                dila_root=self.dila_distill_cfg["dila_root"],
                dila_ckpt_path=self.dila_distill_cfg["dila_ckpt_path"],
                dila_config_path=self.dila_distill_cfg["dila_config_path"],
                teacher_dtype=self.dila_distill_cfg.get("teacher_dtype", "fp32"),
                output_dim=self.dynamics_dila_distill_dim,
                device=self.device,
            )

        # ── Readability-register geometric alignment (R ↔ VGGT hidden state) ──
        self.loss_lambda_readability_geo = float(loss_lambda_readability_geo)
        self.mot_intermediate_layer = int(mot_intermediate_layer)    # 0-based; 4 = layer 5
        self.vggt_intermediate_layer = int(vggt_intermediate_layer)  # index into agg_tokens_list
        self.readability_geo_proj = None  # projects R tokens  → alignment space
        self.vggt_geo_proj = None         # projects VGGT feat → alignment space
        self.vggt_aggregator = None
        if self.loss_lambda_readability_geo > 0.0:
            if int(getattr(self.mot, "num_readability_registers", 0)) <= 0:
                raise ValueError(
                    "`loss_lambda_readability_geo > 0` requires readability registers "
                    "(`model.registers.enabled=true` and `num_readability_tokens > 0`)."
                )
            if not vggt_aggregator_path:
                raise ValueError(
                    "`loss_lambda_readability_geo > 0` requires `vggt_aggregator_path` "
                    "pointing to a VGGT checkpoint."
                )
            video_hidden_dim = int(getattr(self.video_expert, "hidden_dim"))
            # VGGT aggregator layer-23 output: concat of frame + global branch → 2 * embed_dim(1024) = 2048
            vggt_concat_dim = 2048
            proj_dim = int(readability_geo_proj_dim)
            self.readability_geo_proj = nn.Linear(video_hidden_dim, proj_dim).to(torch_dtype)
            self.vggt_geo_proj = nn.Linear(vggt_concat_dim, proj_dim).to(torch_dtype)
            self.vggt_geo_proj.requires_grad_(False)
            self._load_vggt_aggregator(vggt_aggregator_path, torch_dtype)

        # ── VGGT injection ablation (replace R tokens with VGGT hidden features) ──
        self.vggt_inject_as_readability = bool(vggt_inject_as_readability)
        self.vggt_r_inject_proj = None
        if self.vggt_inject_as_readability:
            if int(getattr(self.mot, "num_readability_registers", 0)) <= 0:
                raise ValueError(
                    "`vggt_inject_as_readability=True` requires readability registers "
                    "(`model.registers.enabled=true` and `num_readability_tokens > 0`)."
                )
            if self.vggt_aggregator is None:
                # VGGT not yet loaded by the alignment-loss block; load it now.
                if not vggt_aggregator_path:
                    raise ValueError(
                        "`vggt_inject_as_readability=True` requires `vggt_aggregator_path`."
                    )
                self._load_vggt_aggregator(vggt_aggregator_path, torch_dtype)
            video_hidden_dim = int(getattr(self.video_expert, "hidden_dim"))
            vggt_concat_dim = 2048  # frame branch (1024) + global branch (1024)
            self.vggt_r_inject_proj = nn.Linear(vggt_concat_dim, video_hidden_dim).to(torch_dtype)
            # The learnable R parameters are unused during injection; freeze them.
            if self.mot.readability_registers is not None:
                self.mot.readability_registers.requires_grad_(False)
                logger.info(
                    "Froze mot.readability_registers (overridden by VGGT injection)."
                )

        self.to(self.device)

    def train(self, mode: bool = True):
        super().train(mode)
        for name in ("lam_teacher", "dila_teacher", "cdlam_teacher"):
            teacher = getattr(self, name, None)
            if teacher is not None:
                teacher.eval()
        return self

    @classmethod
    def from_wan22_pretrained(
        cls,
        device: str = "cuda",
        torch_dtype: torch.dtype = torch.bfloat16,
        model_id: str = "Wan-AI/Wan2.2-TI2V-5B",
        tokenizer_model_id: str = "Wan-AI/Wan2.1-T2V-1.3B",
        tokenizer_max_len: int = 512,
        load_text_encoder: bool = True,
        proprio_dim: Optional[int] = None,
        redirect_common_files: bool = True,
        video_dit_config: dict[str, Any] | None = None,
        compact_slicing: dict[str, Any] | None = None,
        action_dit_config: dict[str, Any] | None = None,
        action_dit_pretrained_path: str | None = None,
        skip_dit_load_from_pretrain: bool = False,
        skip_action_dit_load_from_pretrain: bool | None = None,
        mot_checkpoint_mixed_attn: bool = True,
        video_train_shift: float = 5.0,
        video_infer_shift: float = 5.0,
        video_num_train_timesteps: int = 1000,
        action_train_shift: float = 5.0,
        action_infer_shift: float = 5.0,
        action_num_train_timesteps: int = 1000,
        loss_lambda_video: float = 1.0,
        loss_lambda_action: float = 1.0,
        loss_lambda_dynamics_geometry: float = 0.0,
        dynamics_geometry_loss_type: str = "smooth_l1",
        dynamics_geometry_dim: int = 3,
        loss_lambda_dynamics_lam_distill: float = 0.0,
        dynamics_lam_distill_loss_type: str = "mse",
        dynamics_lam_distill_dim: int = 32,
        lam_distill: dict[str, Any] | None = None,
        semantic_lam_moe: dict[str, Any] | None = None,
        dynamics_teacher: dict[str, Any] | None = None,
        loss_lambda_dynamics_cdlam_distill: float = 0.0,
        dynamics_cdlam_distill_loss_type: str = "mse",
        cdlam_distill: dict[str, Any] | None = None,
        loss_lambda_dynamics_dila_distill: float = 0.0,
        dynamics_dila_distill_loss_type: str = "cosine",
        dynamics_dila_distill_dim: int = 256,
        dila_distill: dict[str, Any] | None = None,
        stopgrad_video_kv_for_action: bool = False,
        registers: dict[str, Any] | None = None,
        readability_geo: dict[str, Any] | None = None,
        action_reads_future_video_kv: bool = False,
        future_video_kv_sigma: float = 1.0,
        action_video_layer_indices: Optional[Sequence[int]] = None,
        dynamics_placement: str = "video",
        detach_video_kv_for_dynamics: Optional[bool] = None,
        model_family: Optional[str] = None,
    ):
        if video_dit_config is None:            raise ValueError("`video_dit_config` is required for FastWAM.from_wan22_pretrained().")
        if "text_dim" not in video_dit_config:
            raise ValueError("`video_dit_config['text_dim']` is required for FastWAM.")
        register_cfg = registers or {}
        dynamics_placement = cls._normalize_dynamics_placement(dynamics_placement)
        if dynamics_placement == "action":
            if str(model_family or "").strip().lower() != "wan21_t2v_1_3b":
                raise ValueError(
                    "Action-side dynamics placement requires `model_family=wan21_t2v_1_3b`."
                )
            if int(video_dit_config.get("hidden_dim", -1)) != 1536:
                raise ValueError("Action-side WAN2.1 requires Video hidden_dim=1536.")
            if int((action_dit_config or {}).get("hidden_dim", -1)) != 1024:
                raise ValueError("Action-side WAN2.1 requires Action hidden_dim=1024.")
        register_slot_order = cls._resolve_register_slot_order(register_cfg)
        if register_slot_order == "CRFD":
            if not bool(register_cfg.get("enabled", False)):
                raise ValueError("`registers.slot_order=CRFD` requires `registers.enabled=true`.")
            if int(register_cfg.get("num_readability_tokens", 0)) != 0:
                raise ValueError("`registers.slot_order=CRFD` requires `num_readability_tokens=0`.")
            if int(register_cfg.get("num_dynamics_tokens", 0)) <= 0:
                raise ValueError("`registers.slot_order=CRFD` requires `num_dynamics_tokens > 0`.")
            if not bool(action_reads_future_video_kv):
                raise ValueError("`registers.slot_order=CRFD` requires `action_reads_future_video_kv=true`.")
        dynamics_teacher_type = str((dynamics_teacher or {}).get("type", "lawam")).strip().lower()
        if dynamics_teacher_type not in {"lawam", "dila", "cdlam"}:
            raise ValueError(
                "`model.dynamics_teacher.type` must be one of ['lawam', 'dila', 'cdlam'], "
                f"got {dynamics_teacher_type!r}."
            )
        teacher_weights = (
            float(loss_lambda_dynamics_lam_distill),
            float(loss_lambda_dynamics_dila_distill),
            float(loss_lambda_dynamics_cdlam_distill),
        )
        if sum(weight > 0.0 for weight in teacher_weights) > 1:
            raise ValueError(
                "LaWAM, DiLA, and CD-LAM dynamics distillation losses cannot be enabled "
                "in the same run."
            )
        if bool(action_reads_future_video_kv):
            if float(future_video_kv_sigma) != 1.0:
                raise ValueError(
                    "Single-forward future video K/V requires `future_video_kv_sigma=1.0`; "
                    f"got {float(future_video_kv_sigma)}."
                )
            if bool(video_dit_config.get("action_conditioned", False)):
                raise ValueError("Single-forward future video K/V requires `action_conditioned=false`.")
            if not bool(video_dit_config.get("seperated_timestep", False)):
                raise ValueError("Single-forward future video K/V requires `seperated_timestep=true`.")
            if str(video_dit_config.get("video_attention_mask_mode", "")) != "first_frame_causal":
                raise ValueError(
                    "Single-forward future video K/V requires "
                    "`video_attention_mask_mode='first_frame_causal'`."
                )
        if float(loss_lambda_dynamics_lam_distill) > 0.0:
            if dynamics_teacher_type != "lawam":
                raise ValueError(
                    "`loss.lambda_dynamics_lam_distill > 0` requires "
                    "`model.dynamics_teacher.type=lawam`."
                )
            if not bool(register_cfg.get("enabled", False)) or int(register_cfg.get("num_dynamics_tokens", 0)) <= 0:
                raise ValueError(
                    "`loss.lambda_dynamics_lam_distill > 0` requires typed dynamics registers "
                    "(`model.registers.enabled=true` and `num_dynamics_tokens > 0`)."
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
        if float(loss_lambda_dynamics_dila_distill) > 0.0:
            if dynamics_teacher_type != "dila":
                raise ValueError(
                    "`loss.lambda_dynamics_dila_distill > 0` requires "
                    "`model.dynamics_teacher.type=dila`."
                )
            if bool(video_dit_config.get("action_conditioned", False)):
                raise ValueError(
                    "DiLA current-only D supervision requires `video_dit_config.action_conditioned=false`."
                )
            dila_distill_cfg = dila_distill or {}
            grouped_shape = (
                int(register_cfg.get("num_dynamics_tokens", 0)),
                int(register_cfg.get("num_dynamics_groups", 0)),
                int(register_cfg.get("dynamics_tokens_per_group", 0)),
                int(dila_distill_cfg.get("target_num_groups", 4)),
            )
            if not bool(register_cfg.get("enabled", False)) or grouped_shape != (16, 4, 4, 4):
                raise ValueError(
                    "DiLA distillation requires enabled dynamics registers with "
                    "16 tokens, 4 groups, 4 tokens per group, and 4 target groups; "
                    f"got {grouped_shape}."
                )
            for key in ("dila_root", "dila_ckpt_path", "dila_config_path"):
                if not dila_distill_cfg.get(key):
                    raise ValueError(
                        "`loss.lambda_dynamics_dila_distill > 0` requires "
                        f"`model.dila_distill.{key}`."
                    )
        if float(loss_lambda_dynamics_cdlam_distill) > 0.0:
            if dynamics_teacher_type != "cdlam":
                raise ValueError(
                    "`loss.lambda_dynamics_cdlam_distill > 0` requires "
                    "`model.dynamics_teacher.type=cdlam`."
                )
            if bool(video_dit_config.get("action_conditioned", False)):
                raise ValueError(
                    "CD-LAM current-only D supervision requires "
                    "`video_dit_config.action_conditioned=false`."
                )
            cdlam_distill_cfg = cdlam_distill or {}
            grouped_shape = (
                int(register_cfg.get("num_dynamics_tokens", 0)),
                int(register_cfg.get("num_dynamics_groups", 0)),
                int(register_cfg.get("dynamics_tokens_per_group", 0)),
            )
            if not bool(register_cfg.get("enabled", False)) or grouped_shape != (16, 4, 4):
                raise ValueError(
                    "CD-LAM distillation requires enabled dynamics registers with "
                    f"16 tokens in 4 groups x 4 tokens, got {grouped_shape}."
                )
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

        resolved_layer_indices = None
        if action_dit_config is not None:
            resolved_layer_indices = normalize_action_video_layer_indices(
                action_video_layer_indices,
                video_num_layers=int(video_dit_config["num_layers"]),
                action_num_layers=int(action_dit_config["num_layers"]),
            )

        components = load_wan22_ti2v_5b_components(
            device=device,
            torch_dtype=torch_dtype,
            model_id=model_id,
            tokenizer_model_id=tokenizer_model_id,
            tokenizer_max_len=tokenizer_max_len,
            redirect_common_files=redirect_common_files,
            dit_config=video_dit_config,
            compact_slicing=compact_slicing,
            skip_dit_load_from_pretrain=skip_dit_load_from_pretrain,
            load_text_encoder=load_text_encoder,
        )

        video_expert = components.dit
        action_skip_dit_load_from_pretrain = (
            skip_dit_load_from_pretrain
            if skip_action_dit_load_from_pretrain is None
            else bool(skip_action_dit_load_from_pretrain)
        )
        action_expert = ActionDiT.from_pretrained(
            action_dit_config=action_dit_config,
            action_dit_pretrained_path=action_dit_pretrained_path,
            skip_dit_load_from_pretrain=action_skip_dit_load_from_pretrain,
            action_video_layer_indices=(
                None if resolved_layer_indices is None else list(resolved_layer_indices)
            ),
            video_num_layers=len(video_expert.blocks),
            device=device,
            torch_dtype=torch_dtype,
        )
        if int(action_expert.num_heads) != int(video_expert.num_heads):
            raise ValueError("ActionDiT `num_heads` must match video expert for MoT mixed attention.")
        if int(action_expert.attn_head_dim) != int(video_expert.attn_head_dim):
            raise ValueError("ActionDiT `attn_head_dim` must match video expert for MoT mixed attention.")
        if dynamics_placement == "action":
            if int(getattr(video_expert, "hidden_dim")) != 1536:
                raise ValueError("Constructed WAN2.1 Video expert must have hidden_dim=1536.")
            if not isinstance(action_expert, ActionDiT) or int(action_expert.hidden_dim) != 1024:
                raise ValueError(
                    "Constructed action-side dynamics expert must be ActionDiT with hidden_dim=1024."
                )

        register_cfg = registers or {}
        registers_enabled = bool(register_cfg.get("enabled", False))
        num_readability_registers = int(register_cfg.get("num_readability_tokens", 0)) if registers_enabled else 0
        num_dynamics_registers = int(register_cfg.get("num_dynamics_tokens", 0)) if registers_enabled else 0
        mot = MoT(
            mixtures={"video": video_expert, "action": action_expert},
            mot_checkpoint_mixed_attn=mot_checkpoint_mixed_attn,
            num_readability_registers=num_readability_registers,
            num_dynamics_registers=num_dynamics_registers,
            num_dynamics_groups=(
                int(register_cfg.get("num_dynamics_groups", 0)) if registers_enabled else 0
            ),
            dynamics_tokens_per_group=(
                int(register_cfg.get("dynamics_tokens_per_group", 0)) if registers_enabled else 0
            ),
            register_init_std=float(register_cfg.get("init_std", 0.02)),
            action_video_layer_indices=resolved_layer_indices,
            dynamics_placement=dynamics_placement,
        )

        model = cls(
            video_expert=video_expert,
            action_expert=action_expert,
            mot=mot,
            vae=components.vae,
            text_encoder=components.text_encoder,
            tokenizer=components.tokenizer,
            text_dim=int(video_dit_config["text_dim"]),
            proprio_dim=proprio_dim,
            device=device,
            torch_dtype=torch_dtype,
            video_train_shift=video_train_shift,
            video_infer_shift=video_infer_shift,
            video_num_train_timesteps=video_num_train_timesteps,
            action_train_shift=action_train_shift,
            action_infer_shift=action_infer_shift,
            action_num_train_timesteps=action_num_train_timesteps,
            loss_lambda_video=loss_lambda_video,
            loss_lambda_action=loss_lambda_action,
            loss_lambda_dynamics_geometry=loss_lambda_dynamics_geometry,
            dynamics_geometry_loss_type=dynamics_geometry_loss_type,
            dynamics_geometry_dim=dynamics_geometry_dim,
            loss_lambda_dynamics_lam_distill=loss_lambda_dynamics_lam_distill,
            dynamics_lam_distill_loss_type=dynamics_lam_distill_loss_type,
            dynamics_lam_distill_dim=dynamics_lam_distill_dim,
            lam_distill=lam_distill,
            semantic_lam_moe=semantic_lam_moe,
            dynamics_teacher=dynamics_teacher,
            loss_lambda_dynamics_cdlam_distill=loss_lambda_dynamics_cdlam_distill,
            dynamics_cdlam_distill_loss_type=dynamics_cdlam_distill_loss_type,
            cdlam_distill=cdlam_distill,
            loss_lambda_dynamics_dila_distill=loss_lambda_dynamics_dila_distill,
            dynamics_dila_distill_loss_type=dynamics_dila_distill_loss_type,
            dynamics_dila_distill_dim=dynamics_dila_distill_dim,
            dila_distill=dila_distill,
            stopgrad_video_kv_for_action=stopgrad_video_kv_for_action,
            action_reads_future_video_kv=action_reads_future_video_kv,
            future_video_kv_sigma=future_video_kv_sigma,
            register_slot_order=register_slot_order,
            action_video_layer_indices=resolved_layer_indices,
            dynamics_placement=dynamics_placement,
            detach_video_kv_for_dynamics=detach_video_kv_for_dynamics,
            model_family=model_family,
            loss_lambda_readability_geo=float((readability_geo or {}).get("lambda", 0.0)),
            readability_geo_proj_dim=int((readability_geo or {}).get("proj_dim", 512)),
            vggt_aggregator_path=(readability_geo or {}).get("vggt_model_path", None),
            mot_intermediate_layer=int((readability_geo or {}).get("mot_layer", 4)),
            vggt_intermediate_layer=int((readability_geo or {}).get("vggt_layer", 11)),
            vggt_inject_as_readability=bool((readability_geo or {}).get("inject_as_readability", False)),
        )
        model.model_paths = {
            "video_dit": components.dit_path,
            "vae": components.vae_path,
            "text_encoder": components.text_encoder_path,
            "tokenizer": components.tokenizer_path,
            "action_dit_backbone": (
                "SKIPPED_PRETRAIN" if action_skip_dit_load_from_pretrain else action_dit_pretrained_path
            ),
        }
        return model

    def to(self, *args, **kwargs):
        super().to(*args, **kwargs)
        self.mot.to(*args, **kwargs)
        if self.text_encoder is not None:
            self.text_encoder.to(*args, **kwargs)
        self.vae.to(*args, **kwargs)
        # Keep the frozen DiLA teacher in its configured FP32 dtype while the
        # trainable FastWAM modules use the requested mixed-precision dtype.
        if self.dila_teacher is not None:
            self.dila_teacher.to(device=self.device, dtype=torch.float32)
        return self

    @staticmethod
    def _check_resize_height_width(height, width, num_frames):
        if height % 16 != 0:
            height = (height + 15) // 16 * 16
        if width % 16 != 0:
            width = (width + 15) // 16 * 16
        if num_frames % 4 != 1:
            num_frames = (num_frames + 3) // 4 * 4 + 1
        return height, width, num_frames

    @torch.no_grad()
    def encode_prompt(self, prompt: Union[str, Sequence[str]]):
        if self.text_encoder is None or self.tokenizer is None:
            raise ValueError(
                "Prompt encoding requires loaded text encoder/tokenizer. "
                "Set `load_text_encoder=true` or provide precomputed `context/context_mask`."
            )
        ids, mask = self.tokenizer(prompt, return_mask=True, add_special_tokens=True)
        ids = ids.to(self.device)
        mask = mask.to(self.device, dtype=torch.bool)
        prompt_emb = self.text_encoder(ids, mask)
        # FIXME: original implementation's zero padding is visible in cross-attn.
        seq_lens = mask.gt(0).sum(dim=1).long()
        for i, v in enumerate(seq_lens):
            prompt_emb[i, v:] = 0
        mask = torch.ones_like(mask)
        return prompt_emb.to(device=self.device), mask

    def _append_proprio_to_context(
        self,
        context: torch.Tensor,
        context_mask: torch.Tensor,
        proprio: Optional[torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.proprio_encoder is None or proprio is None:
            return context, context_mask
        if proprio.ndim != 2:
            raise ValueError(f"`proprio` must be 2D [B, D], got shape {tuple(proprio.shape)}")
        if self.proprio_dim is None or proprio.shape[1] != self.proprio_dim:
            raise ValueError(
                f"`proprio` last dim must be {self.proprio_dim}, got {proprio.shape[1]}"
            )
        head = self.proprio_encoder
        head_input = proprio.to(device=self.device, dtype=context.dtype).unsqueeze(1)
        if head.weight.device.type == "cuda" and "metax" in torch.__version__ and head.weight.dtype == torch.bfloat16:
            # ZeRO may shift parameter pointers; selecting the first proprio
            # timestep can also leave a strided input. Keep MACA BF16 GEMM
            # operands contiguous/aligned without changing parameter storage.
            if not head_input.is_contiguous() or head_input.data_ptr() % 16:
                head_input = head_input.clone(memory_format=torch.contiguous_format)
            weight = head.weight.clone() if head.weight.data_ptr() % 16 else head.weight
            bias = head.bias
            if bias is not None and bias.data_ptr() % 16:
                bias = bias.clone()
            proprio_token = F.linear(head_input, weight, bias).to(dtype=context.dtype)
        else:
            proprio_token = head(head_input).to(dtype=context.dtype) # [B, 1, D]
        proprio_mask = torch.ones((context_mask.shape[0], 1), dtype=torch.bool, device=context_mask.device)
        return (
            torch.cat([context, proprio_token], dim=1),
            torch.cat([context_mask, proprio_mask], dim=1),
        )

    @torch.no_grad()
    def _encode_video_latents(self, video_tensor, tiled=False, tile_size=(30, 52), tile_stride=(15, 26)):
        z = self.vae.encode(
            video_tensor,
            device=self.device,
            tiled=tiled,
            tile_size=tile_size,
            tile_stride=tile_stride,
        )
        return z

    @torch.no_grad()
    def _encode_input_image_latents_tensor(self, input_image: torch.Tensor, tiled=False, tile_size=(30, 52), tile_stride=(15, 26)):
        if input_image.ndim == 3:
            input_image = input_image.unsqueeze(0)
        if input_image.ndim != 4 or input_image.shape[0] != 1 or input_image.shape[1] != 3:
            raise ValueError(
                f"`input_image` must have shape [1,3,H,W] or [3,H,W], got {tuple(input_image.shape)}"
            )
        image = input_image.to(device=self.device)[0].unsqueeze(1)
        z = self.vae.encode([image], device=self.device, tiled=tiled, tile_size=tile_size, tile_stride=tile_stride)
        if isinstance(z, list):
            z = z[0].unsqueeze(0)
        return z

    def _decode_latents(self, latents, tiled=False, tile_size=(30, 52), tile_stride=(15, 26)):
        video_tensor = self.vae.decode(latents, device=self.device, tiled=tiled, tile_size=tile_size, tile_stride=tile_stride)
        video_tensor = video_tensor.squeeze(0).detach().float().clamp(-1, 1)
        video_tensor = ((video_tensor + 1.0) * 127.5).to(torch.uint8).cpu()
        frames = []
        for t in range(video_tensor.shape[1]):
            frame = video_tensor[:, t].permute(1, 2, 0).numpy()
            frames.append(Image.fromarray(frame))
        return frames

    def build_inputs(self, sample, tiled: bool = False):
        video = sample["video"]
        if "context" not in sample or "context_mask" not in sample:
            raise ValueError(
                "FastWAM training requires `sample['context']` and `sample['context_mask']`."
            )
        context = sample["context"]
        context_mask = sample["context_mask"]
        semantic_context_mask = sample.get("semantic_context_mask", None)
        if self.semantic_lam_moe_enabled and semantic_context_mask is None:
            raise ValueError(
                "Semantic LA MoE requires `sample['semantic_context_mask']`; "
                "the dataset must preserve the pre-padding instruction mask."
            )
        proprio = sample.get("proprio", None)
        if video.ndim != 5:
            raise ValueError(f"`sample['video']` must be 5D [B, 3, T, H, W], got shape {tuple(video.shape)}")
        if video.shape[1] != 3:
            raise ValueError(f"`sample['video']` channel dimension must be 3, got shape {tuple(video.shape)}")

        batch_size, _, num_frames, height, width = video.shape
        if height % 16 != 0 or width % 16 != 0:
            raise ValueError(
                f"Video spatial dims must be multiples of 16, got H={height}, W={width}"
            )
        if num_frames % 4 != 1:
            raise ValueError(f"Video T must satisfy T % 4 == 1, got T={num_frames}")
        if num_frames <= 1:
            raise ValueError(f"Video T must be > 1 for action-conditioned training, got T={num_frames}")

        if "action" not in sample:
            raise ValueError("`sample['action']` is required for FastWAM training.")

        action = sample["action"]
        if action.ndim != 3:
            raise ValueError(f"`sample['action']` must be 3D [B, T, a_dim], got shape {tuple(action.shape)}")
        action_horizon = int(action.shape[1])
        if action_horizon % (num_frames - 1) != 0:
            raise ValueError(
                f"`sample['action']` temporal dimension must be divisible by video transitions ({num_frames - 1}), got {action_horizon}"
            )

        action_is_pad = sample.get("action_is_pad", None)
        if action_is_pad is not None:
            if action_is_pad.ndim != 2:
                raise ValueError(
                    f"`sample['action_is_pad']` must be 2D [B, T], got shape {tuple(action_is_pad.shape)}"
                )
            if action_is_pad.shape[0] != batch_size or action_is_pad.shape[1] != action_horizon:
                raise ValueError(
                    "`sample['action_is_pad']` shape mismatch: "
                    f"got {tuple(action_is_pad.shape)} vs expected ({batch_size}, {action_horizon})"
                )

        image_is_pad = sample.get("image_is_pad", None)
        if image_is_pad is not None:
            if image_is_pad.ndim != 2:
                raise ValueError(
                    f"`sample['image_is_pad']` must be 2D [B, T], got shape {tuple(image_is_pad.shape)}"
                )
            if image_is_pad.shape[0] != batch_size or image_is_pad.shape[1] != num_frames:
                raise ValueError(
                    "`sample['image_is_pad']` shape mismatch: "
                    f"got {tuple(image_is_pad.shape)} vs expected ({batch_size}, {num_frames})"
                )
        
        input_video = video.to(device=self.device, dtype=self.torch_dtype, non_blocking=True)
        input_latents = self._encode_video_latents(input_video, tiled=tiled)

        first_frame_latents = None
        fuse_flag = False
        if getattr(self.video_expert, "fuse_vae_embedding_in_latents", False):
            first_frame_latents = input_latents[:, :, 0:1]
            fuse_flag = True

        if context.ndim != 3 or context_mask.ndim != 2:
            raise ValueError(
                f"`context/context_mask` must be [B,L,D]/[B,L], got {tuple(context.shape)} and {tuple(context_mask.shape)}"
            )
        if semantic_context_mask is not None:
            if semantic_context_mask.ndim != 2 or semantic_context_mask.shape != context.shape[:2]:
                raise ValueError(
                    "`sample['semantic_context_mask']` must match the unextended context shape "
                    f"{tuple(context.shape[:2])}, got {tuple(semantic_context_mask.shape)}."
                )
        context = context.to(device=self.device, dtype=self.torch_dtype, non_blocking=True)
        context_mask = context_mask.to(device=self.device, dtype=torch.bool, non_blocking=True)
        if semantic_context_mask is not None:
            semantic_context_mask = semantic_context_mask.to(
                device=self.device,
                dtype=torch.bool,
                non_blocking=True,
            )
        if self.proprio_encoder is not None:
            if proprio is None:
                raise ValueError("`sample['proprio']` is required when `proprio_dim` is enabled.")
            if proprio.ndim != 3:
                raise ValueError(f"`sample['proprio']` must be 3D [B, T, d], got shape {tuple(proprio.shape)}")
            if proprio.shape[2] != self.proprio_dim:
                raise ValueError(
                    f"`sample['proprio']` last dim must be {self.proprio_dim}, got {proprio.shape[2]}"
                )
            proprio = proprio[:, 0, :] # [B, D]
            context, context_mask = self._append_proprio_to_context(
                context=context,
                context_mask=context_mask,
                proprio=proprio.to(device=self.device, dtype=self.torch_dtype),
            )
            if semantic_context_mask is not None:
                semantic_context_mask = torch.cat(
                    [
                        semantic_context_mask,
                        torch.zeros(
                            (batch_size, 1),
                            dtype=torch.bool,
                            device=semantic_context_mask.device,
                        ),
                    ],
                    dim=1,
                )
        action = action.to(device=self.device, dtype=self.torch_dtype, non_blocking=True)

        if action_is_pad is not None:
            action_is_pad = action_is_pad.to(device=self.device, dtype=torch.bool, non_blocking=True)
        if image_is_pad is not None:
            image_is_pad = image_is_pad.to(device=self.device, dtype=torch.bool, non_blocking=True)

        dynamics_geometry_tokens = sample.get("dynamics_geometry_tokens", None)
        dynamics_geometry_mask = sample.get("dynamics_geometry_mask", None)
        if dynamics_geometry_tokens is None:
            if self.loss_lambda_dynamics_geometry > 0.0:
                raise ValueError(
                    "`loss.lambda_dynamics_geometry > 0` requires "
                    "`sample['dynamics_geometry_tokens']` from the offline MoGe-2 geometry cache."
                )
        else:
            if dynamics_geometry_tokens.ndim != 3:
                raise ValueError(
                    "`sample['dynamics_geometry_tokens']` must be 3D [B, D, G], "
                    f"got shape {tuple(dynamics_geometry_tokens.shape)}."
                )
            if int(dynamics_geometry_tokens.shape[0]) != batch_size:
                raise ValueError(
                    "`sample['dynamics_geometry_tokens']` batch mismatch: "
                    f"got {dynamics_geometry_tokens.shape[0]} vs expected {batch_size}."
                )
            if int(dynamics_geometry_tokens.shape[2]) != self.dynamics_geometry_dim:
                raise ValueError(
                    "`sample['dynamics_geometry_tokens']` geometry dim mismatch: "
                    f"got {dynamics_geometry_tokens.shape[2]} vs expected {self.dynamics_geometry_dim}."
                )
            dynamics_geometry_tokens = dynamics_geometry_tokens.to(
                device=self.device,
                dtype=self.torch_dtype,
                non_blocking=True,
            )

        if dynamics_geometry_mask is not None:
            if dynamics_geometry_tokens is None:
                raise ValueError("`sample['dynamics_geometry_mask']` was provided without geometry tokens.")
            if dynamics_geometry_mask.ndim != 2:
                raise ValueError(
                    "`sample['dynamics_geometry_mask']` must be 2D [B, D], "
                    f"got shape {tuple(dynamics_geometry_mask.shape)}."
                )
            if dynamics_geometry_mask.shape[:2] != dynamics_geometry_tokens.shape[:2]:
                raise ValueError(
                    "`sample['dynamics_geometry_mask']` shape mismatch: "
                    f"got {tuple(dynamics_geometry_mask.shape)} vs tokens {tuple(dynamics_geometry_tokens.shape[:2])}."
                )
            dynamics_geometry_mask = dynamics_geometry_mask.to(
                device=self.device,
                dtype=torch.bool,
                non_blocking=True,
            )

        return {
            "context": context,
            "context_mask": context_mask,
            "semantic_context_mask": semantic_context_mask,
            "input_latents": input_latents,
            "first_frame_latents": first_frame_latents,
            "fuse_vae_embedding_in_latents": fuse_flag,
            "action": action,
            "action_is_pad": action_is_pad,
            "image_is_pad": image_is_pad,
            "dynamics_geometry_tokens": dynamics_geometry_tokens,
            "dynamics_geometry_mask": dynamics_geometry_mask,
        }

    @torch.no_grad()
    def _build_mot_attention_mask(
        self,
        video_seq_len: int,
        action_seq_len: int,
        video_tokens_per_frame: int,
        device: torch.device,
        register_layout: Optional[dict[str, Any]] = None,
        dynamics_prefix_len: int = 0,
    ) -> torch.Tensor:
        video_seq_len = int(video_seq_len)
        action_seq_len = int(action_seq_len)
        video_tokens_per_frame = int(video_tokens_per_frame)
        if video_seq_len <= 0 or action_seq_len < 0 or video_tokens_per_frame <= 0:
            raise ValueError(
                "Attention-mask lengths must satisfy video>0, action>=0, tokens_per_frame>0; "
                f"got video={video_seq_len}, action={action_seq_len}, "
                f"tokens_per_frame={video_tokens_per_frame}."
            )
        dynamics_prefix_len = int(dynamics_prefix_len)
        if dynamics_prefix_len < 0 or dynamics_prefix_len > int(action_seq_len):
            raise ValueError(
                "`dynamics_prefix_len` must be within the Action sequence: "
                f"D={dynamics_prefix_len}, action_seq_len={action_seq_len}."
            )
        if register_layout is not None and dynamics_prefix_len > 0:
            raise ValueError(
                "Video register layout and action `dynamics_prefix_len` are mutually exclusive."
            )
        total_seq_len = video_seq_len + action_seq_len
        mask = torch.zeros((total_seq_len, total_seq_len), dtype=torch.bool, device=device)

        if register_layout is not None:
            c_len = int(register_layout["c_len"])
            r_len = int(register_layout["r_len"])
            d_len = int(register_layout["d_len"])
            f_len = int(register_layout["f_len"])
            if c_len + r_len + d_len + f_len != video_seq_len:
                raise ValueError(
                    "Register layout does not match video sequence length: "
                    f"C/R/D/F={c_len}/{r_len}/{d_len}/{f_len}, video_seq_len={video_seq_len}."
                )

            slices = FastWAM._register_slot_slices(register_layout)
            c = slices["C"]
            r = slices["R"]
            d = slices["D"]
            f = slices["F"]
            a = slice(video_seq_len, total_seq_len)

            slot_order = FastWAM._normalize_register_slot_order(
                register_layout.get("slot_order", "CRDF")
            )
            if slot_order == "CRFD":
                if r_len != 0:
                    raise ValueError(
                        "CRFD register layout requires `r_len=0` "
                        "(`num_readability_tokens=0`)."
                    )
                if d_len <= 0:
                    raise ValueError(
                        "CRFD register layout requires `d_len>0` "
                        "(`num_dynamics_tokens > 0`)."
                    )
                if not bool(getattr(self, "action_reads_future_video_kv", False)):
                    raise ValueError(
                        "CRFD register layout requires `action_reads_future_video_kv=true`."
                    )
            # Typed causal/readability mask. CRFD lets D consume future F tokens.
            mask[c, c] = True
            if r_len > 0:
                mask[r, c] = True
                mask[r, r] = True
                if d_len > 0:
                    mask[r, d] = True
            if d_len > 0:
                mask[d, c] = True
                mask[d, d] = True
                if slot_order == "CRFD" and f_len > 0:
                    mask[d, f] = True
            if f_len > 0:
                mask[f, c] = True
                if d_len > 0 and slot_order == "CRDF":
                    mask[f, d] = True
                mask[f, f] = True
            mask[a, c] = True
            if r_len > 0:
                mask[a, r] = True
            if d_len > 0:
                mask[a, d] = True
            if bool(getattr(self, "action_reads_future_video_kv", False)) and f_len > 0:
                mask[a, f] = True
            mask[a, a] = True
            return mask

        # video -> video
        mask[:video_seq_len, :video_seq_len] = self.video_expert.build_video_to_video_mask(
            video_seq_len=video_seq_len,
            video_tokens_per_frame=video_tokens_per_frame,
            device=device,
        )
        if dynamics_prefix_len > 0:
            d_start = video_seq_len
            d_end = d_start + dynamics_prefix_len
            a_start = d_end
            # D reads all cached C/F and D, while A keeps full-chunk visibility.
            mask[d_start:d_end, :video_seq_len] = True
            mask[d_start:d_end, d_start:d_end] = True
            mask[a_start:, :video_seq_len] = True
            mask[a_start:, d_start:] = True
            return mask
        # action -> action
        mask[video_seq_len:, video_seq_len:] = True
        if bool(getattr(self, "action_reads_future_video_kv", False)):
            # Every action query reads the full video sequence, including future frames.
            mask[video_seq_len:, :video_seq_len] = True
        else:
            # Default policy path only exposes the current observation frame.
            first_frame_tokens = min(video_tokens_per_frame, video_seq_len)
            mask[video_seq_len:, :first_frame_tokens] = True
        return mask

    @staticmethod
    def _build_future_video_substrate_latents(
        first_frame_latents: torch.Tensor,
        latent_shape: Sequence[int],
        *,
        generator: Optional[torch.Generator] = None,
        rand_device: Optional[Union[str, torch.device]] = None,
    ) -> torch.Tensor:
        """Create a pure-noise future latent while keeping the current frame clean."""
        shape = tuple(int(v) for v in latent_shape)
        if first_frame_latents.ndim != 5 or int(first_frame_latents.shape[2]) != 1:
            raise ValueError(
                "`first_frame_latents` must have shape [B,C,1,H,W], got "
                f"{tuple(first_frame_latents.shape)}."
            )
        if len(shape) != 5:
            raise ValueError(f"`latent_shape` must be 5D [B,C,T,H,W], got {shape}.")
        expected = (
            int(first_frame_latents.shape[0]),
            int(first_frame_latents.shape[1]),
            int(first_frame_latents.shape[3]),
            int(first_frame_latents.shape[4]),
        )
        actual = (shape[0], shape[1], shape[3], shape[4])
        if actual != expected:
            raise ValueError(
                "`latent_shape` must match first-frame batch/channel/spatial dimensions: "
                f"got {actual}, expected {expected}."
            )
        if shape[2] <= 1:
            raise ValueError(
                "Single-forward future video K/V requires at least one future latent frame; "
                f"got latent T={shape[2]}."
            )

        sample_device = first_frame_latents.device if rand_device is None else torch.device(rand_device)
        future_latents = torch.randn(
            (shape[0], shape[1], shape[2] - 1, shape[3], shape[4]),
            generator=generator,
            device=sample_device,
            dtype=torch.float32,
        ).to(device=first_frame_latents.device, dtype=first_frame_latents.dtype)
        return torch.cat([first_frame_latents, future_latents], dim=2)

    def _prefill_future_video_kv(
        self,
        *,
        latents_video: torch.Tensor,
        action_seq_len: int,
        context: torch.Tensor,
        context_mask: torch.Tensor,
        fuse_vae_embedding_in_latents: bool,
        probe: Optional[Any] = None,
        dynamics_prefix_len: int = 0,
    ) -> dict[str, Any]:
        if self.future_video_kv_sigma != 1.0:
            raise ValueError(
                "Single-forward future video K/V requires `future_video_kv_sigma=1.0`; "
                f"got {self.future_video_kv_sigma}."
            )
        return self._prefill_video_kv_at_sigma(
            latents_video=latents_video,
            action_seq_len=action_seq_len,
            context=context,
            context_mask=context_mask,
            fuse_vae_embedding_in_latents=fuse_vae_embedding_in_latents,
            sigma=self.future_video_kv_sigma,
            path="Fsub-deploy",
            probe=probe,
            dynamics_prefix_len=dynamics_prefix_len,
        )

    def _prefill_video_kv_at_sigma(
        self,
        *,
        latents_video: torch.Tensor,
        action_seq_len: int,
        context: torch.Tensor,
        context_mask: torch.Tensor,
        fuse_vae_embedding_in_latents: bool,
        sigma: float,
        path: str,
        probe: Optional[Any] = None,
        dynamics_prefix_len: int = 0,
    ) -> dict[str, Any]:
        sigma = float(sigma)
        if not 0.0 <= sigma <= 1.0:
            raise ValueError(f"Analysis video sigma must be in [0,1], got {sigma}.")
        timestep_value = sigma * float(self.train_video_scheduler.num_train_timesteps)
        timestep_video = torch.full(
            (latents_video.shape[0],),
            timestep_value,
            device=latents_video.device,
            dtype=latents_video.dtype,
        )
        if self._action_dynamics_prefix_len() > 0:
            context = context.detach()
        video_pre = self.video_expert.pre_dit(
            x=latents_video,
            timestep=timestep_video,
            context=context,
            context_mask=context_mask,
            action=None,
            fuse_vae_embedding_in_latents=fuse_vae_embedding_in_latents,
        )
        video_pre = self._augment_video_pre_with_registers(video_pre)
        video_seq_len = int(video_pre["tokens"].shape[1])
        tokens_per_frame = int(video_pre["meta"]["tokens_per_frame"])
        register_layout = self._video_register_layout(video_pre)
        attention_mask = self._build_mot_attention_mask(
            video_seq_len=video_seq_len,
            action_seq_len=int(action_seq_len),
            video_tokens_per_frame=tokens_per_frame,
            device=video_pre["tokens"].device,
            register_layout=register_layout,
            dynamics_prefix_len=dynamics_prefix_len,
        )
        if probe is not None:
            if not hasattr(probe, "begin_video"):
                raise TypeError("`probe` must implement begin_video(...).")
            probe.begin_video(
                seq_len=video_seq_len,
                tokens_per_frame=tokens_per_frame,
                register_layout=register_layout,
                path=path,
                sigma=sigma,
                grid_size=video_pre["meta"].get("grid_size"),
                extra_metadata={"timestep": timestep_value},
            )
        video_kv_cache = self.mot.prefill_video_cache(
            video_tokens=video_pre["tokens"],
            video_freqs=video_pre["freqs"],
            video_t_mod=video_pre["t_mod"],
            video_context_payload={
                "context": video_pre["context"],
                "mask": video_pre["context_mask"],
            },
            video_attention_mask=attention_mask[:video_seq_len, :video_seq_len],
            **({} if probe is None else {"probe": probe}),
        )
        if not torch.is_grad_enabled():
            video_kv_cache = [
                {key: value.detach() for key, value in layer_cache.items()}
                for layer_cache in video_kv_cache
            ]
        return {
            "video_pre": video_pre,
            "video_kv_cache": video_kv_cache,
            "attention_mask": attention_mask,
            "video_seq_len": video_seq_len,
            "tokens_per_frame": tokens_per_frame,
            "timestep": timestep_value,
            "path": str(path),
            "sigma": sigma,
            "register_layout": register_layout,
        }

    @torch.no_grad()
    def prefill_video_analysis_cache(
        self,
        *,
        latents_video: torch.Tensor,
        action_seq_len: int,
        context: torch.Tensor,
        context_mask: torch.Tensor,
        sigma: float,
        path: str,
        fuse_vae_embedding_in_latents: Optional[bool] = None,
        probe: Optional[Any] = None,
    ) -> dict[str, Any]:
        """Collect a frozen WAN video cache for an explicitly labelled analysis path."""
        if fuse_vae_embedding_in_latents is None:
            fuse_vae_embedding_in_latents = bool(
                getattr(self.video_expert, "fuse_vae_embedding_in_latents", False)
            )
        dynamics_prefix_len = self._action_dynamics_prefix_len()
        analysis_context = context.to(device=self.device, dtype=self.torch_dtype)
        if dynamics_prefix_len > 0:
            analysis_context = analysis_context.detach()
        return self._prefill_video_kv_at_sigma(
            latents_video=latents_video.to(device=self.device, dtype=self.torch_dtype),
            action_seq_len=int(action_seq_len) + dynamics_prefix_len,
            context=analysis_context,
            context_mask=context_mask.to(device=self.device, dtype=torch.bool),
            fuse_vae_embedding_in_latents=bool(fuse_vae_embedding_in_latents),
            sigma=float(sigma),
            path=str(path),
            probe=probe,
            dynamics_prefix_len=dynamics_prefix_len,
        )

    def build_analysis_noised_video_latents(
        self,
        clean_latents: torch.Tensor,
        noise: torch.Tensor,
        *,
        sigma: float,
        preserve_current: bool = True,
    ) -> torch.Tensor:
        """Mix a clean oracle video with fixed noise at a normalized flow sigma."""
        if clean_latents.shape != noise.shape:
            raise ValueError(
                f"`clean_latents` and `noise` must match, got {tuple(clean_latents.shape)} "
                f"and {tuple(noise.shape)}."
            )
        sigma = float(sigma)
        if not 0.0 <= sigma <= 1.0:
            raise ValueError(f"Analysis video sigma must be in [0,1], got {sigma}.")
        timestep = torch.full(
            (clean_latents.shape[0],),
            sigma * float(self.train_video_scheduler.num_train_timesteps),
            device=clean_latents.device,
            dtype=clean_latents.dtype,
        )
        noised = self.train_video_scheduler.add_noise(clean_latents, noise, timestep)
        if preserve_current:
            noised = noised.clone()
            noised[:, :, 0:1] = clean_latents[:, :, 0:1]
        return noised

    def _augment_video_pre_with_registers(
        self,
        video_pre: dict[str, Any],
        vggt_r_override: Optional[torch.Tensor] = None,
    ) -> dict[str, Any]:
        if self._normalize_dynamics_placement(
            getattr(self, "dynamics_placement", "video")
        ) == "action":
            if video_pre.get("meta", {}).get("register_layout") is not None:
                raise ValueError(
                    "Action-side dynamics Video payload must not contain register layout metadata."
                )
            if vggt_r_override is not None:
                raise ValueError("Action-side dynamics placement does not support readability injection.")
            return video_pre
        if not bool(getattr(self.mot, "typed_registers_enabled", False)):
            return video_pre

        r_len = int(getattr(self.mot, "num_readability_registers", 0))
        d_len = int(getattr(self.mot, "num_dynamics_registers", 0))
        if r_len + d_len <= 0:
            return video_pre

        slot_order = self._normalize_register_slot_order(
            getattr(self, "register_slot_order", "CRDF")
        )

        tokens = video_pre["tokens"]
        batch_size, video_seq_len, hidden_dim = tokens.shape
        c_len = min(int(video_pre["meta"]["tokens_per_frame"]), video_seq_len)
        f_len = video_seq_len - c_len

        slot_tokens: dict[str, torch.Tensor] = {"C": tokens[:, :c_len]}
        if r_len > 0:
            if vggt_r_override is not None:
                # Injection ablation: use VGGT features instead of learnable registers.
                slot_tokens["R"] = vggt_r_override.to(device=tokens.device, dtype=tokens.dtype)
            else:
                r_tokens = self.mot.readability_registers.to(device=tokens.device, dtype=tokens.dtype)
                slot_tokens["R"] = r_tokens.unsqueeze(0).expand(batch_size, -1, -1)
        if d_len > 0:
            d_tokens = self.mot.dynamics_registers.to(device=tokens.device, dtype=tokens.dtype)
            group_embeddings = getattr(self.mot, "dynamics_temporal_group_embeddings", None)
            within_embeddings = getattr(self.mot, "dynamics_within_group_embeddings", None)
            if group_embeddings is not None or within_embeddings is not None:
                if group_embeddings is None or within_embeddings is None:
                    raise ValueError("Grouped dynamics register embeddings must be configured together.")
                group_embeddings = group_embeddings.to(device=tokens.device, dtype=tokens.dtype)
                within_embeddings = within_embeddings.to(device=tokens.device, dtype=tokens.dtype)
                positional = group_embeddings[:, None, :] + within_embeddings[None, :, :]
                if int(positional.numel()) != int(d_tokens.numel()):
                    raise ValueError(
                        "Grouped dynamics embedding shape does not match dynamics registers: "
                        f"positional={tuple(positional.shape)}, registers={tuple(d_tokens.shape)}."
                    )
                d_tokens = d_tokens + positional.reshape_as(d_tokens)
            slot_tokens["D"] = d_tokens.unsqueeze(0).expand(batch_size, -1, -1)
        slot_tokens["F"] = tokens[:, c_len:]
        slot_lengths = {"C": c_len, "R": r_len, "D": d_len, "F": f_len}
        pieces = [slot_tokens[slot] for slot in slot_order if slot_lengths[slot] > 0]
        tokens_aug = torch.cat(pieces, dim=1)
        if tokens_aug.shape[-1] != hidden_dim:
            raise ValueError(
                f"Register hidden dim mismatch: got {tokens_aug.shape[-1]} vs video hidden dim {hidden_dim}."
            )

        freqs = video_pre["freqs"]
        reg_freqs = freqs.new_zeros((r_len + d_len, *freqs.shape[1:]))
        slot_freqs = {
            "C": freqs[:c_len],
            "R": reg_freqs[:r_len],
            "D": reg_freqs[r_len:],
            "F": freqs[c_len:],
        }
        freqs_aug = torch.cat([slot_freqs[slot] for slot in slot_order], dim=0)

        t_mod = video_pre["t_mod"]
        if t_mod.ndim == 4:
            reg_t_mod = t_mod[:, :1].expand(-1, r_len + d_len, -1, -1)
            slot_t_mod = {
                "C": t_mod[:, :c_len],
                "R": reg_t_mod[:, :r_len],
                "D": reg_t_mod[:, r_len:],
                "F": t_mod[:, c_len:],
            }
            t_mod_aug = torch.cat([slot_t_mod[slot] for slot in slot_order], dim=1)
        else:
            t_mod_aug = t_mod

        context_mask = video_pre["context_mask"]
        if context_mask.ndim == 3:
            reg_context_mask = context_mask[:, :1].expand(-1, r_len + d_len, -1)
            slot_context_mask = {
                "C": context_mask[:, :c_len],
                "R": reg_context_mask[:, :r_len],
                "D": reg_context_mask[:, r_len:],
                "F": context_mask[:, c_len:],
            }
            context_mask_aug = torch.cat(
                [slot_context_mask[slot] for slot in slot_order], dim=1
            )
        elif context_mask.ndim == 4:
            reg_context_mask = context_mask[:, :, :1].expand(-1, -1, r_len + d_len, -1)
            slot_context_mask = {
                "C": context_mask[:, :, :c_len],
                "R": reg_context_mask[:, :, :r_len],
                "D": reg_context_mask[:, :, r_len:],
                "F": context_mask[:, :, c_len:],
            }
            context_mask_aug = torch.cat(
                [slot_context_mask[slot] for slot in slot_order], dim=2
            )
        else:
            raise ValueError(f"Unsupported video context mask shape: {tuple(context_mask.shape)}")

        augmented = dict(video_pre)
        augmented["tokens"] = tokens_aug
        augmented["freqs"] = freqs_aug
        augmented["t_mod"] = t_mod_aug
        augmented["context_mask"] = context_mask_aug
        augmented["meta"] = dict(video_pre["meta"])
        register_layout = {
            "c_len": c_len,
            "r_len": r_len,
            "d_len": d_len,
            "f_len": f_len,
            "original_video_seq_len": video_seq_len,
            "augmented_video_seq_len": int(tokens_aug.shape[1]),
        }
        # Keep legacy metadata byte-for-byte compatible; record the order only
        # when the new physical layout is selected.
        if slot_order != "CRDF":
            register_layout["slot_order"] = slot_order
        augmented["meta"]["register_layout"] = register_layout
        return augmented

    @staticmethod
    def _strip_video_register_tokens(video_tokens: torch.Tensor, video_pre: dict[str, Any]) -> torch.Tensor:
        layout = video_pre.get("meta", {}).get("register_layout")
        if layout is None:
            return video_tokens
        c_len = int(layout["c_len"])
        r_len = int(layout["r_len"])
        d_len = int(layout["d_len"])
        f_len = int(layout["f_len"])
        expected_len = c_len + r_len + d_len + f_len
        if int(video_tokens.shape[1]) != expected_len:
            raise ValueError(
                "Video output length does not match register layout: "
                f"tokens={video_tokens.shape[1]}, expected={expected_len}."
            )
        slices = FastWAM._register_slot_slices(layout)
        return torch.cat([video_tokens[:, slices["C"]], video_tokens[:, slices["F"]]], dim=1)

    def _video_register_layout(self, video_pre: dict[str, Any]) -> Optional[dict[str, Any]]:
        layout = video_pre.get("meta", {}).get("register_layout")
        if self._normalize_dynamics_placement(
            getattr(self, "dynamics_placement", "video")
        ) == "action":
            if layout is not None:
                raise ValueError(
                    "Action-side dynamics Video payload must not contain register layout metadata."
                )
            return None
        return layout

    def _get_dynamics_register_tokens(
        self,
        video_tokens: torch.Tensor,
        video_pre: dict[str, Any],
    ) -> torch.Tensor:
        layout = self._video_register_layout(video_pre)
        if layout is None or int(layout["d_len"]) <= 0:
            raise ValueError(
                "Dynamics-register supervision requires typed dynamics registers; "
                "enable typed dynamics registers "
                "(`model.registers.enabled=true` and `num_dynamics_tokens > 0`)."
            )
        c_len = int(layout["c_len"])
        r_len = int(layout["r_len"])
        d_len = int(layout["d_len"])
        f_len = int(layout["f_len"])
        expected_len = c_len + r_len + d_len + f_len
        if int(video_tokens.shape[1]) != expected_len:
            raise ValueError(
                "Video output length does not match register layout: "
                f"tokens={video_tokens.shape[1]}, expected={expected_len}."
            )
        d = self._register_slot_slices(layout)["D"]
        return video_tokens[:, d]

    def _action_dynamics_prefix_len(self) -> int:
        if self._normalize_dynamics_placement(
            getattr(self, "dynamics_placement", "video")
        ) != "action":
            return 0
        return int(getattr(self.mot, "num_dynamics_registers", 0))

    def _action_dynamics_input_tokens(
        self,
        *,
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        d_tokens = self.mot.dynamics_registers.to(device=device, dtype=dtype)
        group_embeddings = getattr(self.mot, "dynamics_temporal_group_embeddings", None)
        within_embeddings = getattr(self.mot, "dynamics_within_group_embeddings", None)
        if group_embeddings is not None or within_embeddings is not None:
            if group_embeddings is None or within_embeddings is None:
                raise ValueError("Grouped dynamics register embeddings must be configured together.")
            positional = (
                group_embeddings.to(device=device, dtype=dtype)[:, None, :]
                + within_embeddings.to(device=device, dtype=dtype)[None, :, :]
            )
            if int(positional.numel()) != int(d_tokens.numel()):
                raise ValueError(
                    "Grouped dynamics embedding shape does not match dynamics registers: "
                    f"positional={tuple(positional.shape)}, registers={tuple(d_tokens.shape)}."
                )
            d_tokens = d_tokens + positional.reshape_as(d_tokens)
        return d_tokens.unsqueeze(0).expand(int(batch_size), -1, -1)

    @staticmethod
    def _parse_lam_teacher_dtype(dtype: Any) -> torch.dtype:
        if isinstance(dtype, torch.dtype):
            return dtype
        key = str(dtype).strip().lower()
        if key in {"bf16", "bfloat16", "torch.bfloat16"}:
            return torch.bfloat16
        if key in {"fp16", "float16", "torch.float16"}:
            return torch.float16
        if key in {"fp32", "float32", "torch.float32"}:
            return torch.float32
        raise ValueError(
            f"Unsupported `model.lam_distill.teacher_dtype`: {dtype!r}. "
            "Expected one of: bf16, fp16, fp32."
        )

    @staticmethod
    def _lam_import_root(lam_root: Optional[str]) -> Optional[Path]:
        if not lam_root:
            return None
        root = Path(str(lam_root)).expanduser()
        return root.parent if root.name == "latent_action_model" else root

    @staticmethod
    def _resolve_lam_path(path_value: Any, lam_root: Optional[str], name: str) -> Path:
        if path_value is None or str(path_value).strip() == "":
            raise ValueError(
                f"`loss.lambda_dynamics_lam_distill > 0` requires "
                f"`model.lam_distill.{name}`."
            )
        path = Path(str(path_value)).expanduser()
        if path.is_absolute():
            if not path.exists():
                raise FileNotFoundError(f"LAM distill {name} not found: {path}")
            return path

        candidates = [Path.cwd() / path]
        if lam_root:
            root = Path(str(lam_root)).expanduser()
            candidates.append(root / path)
            if root.name == "latent_action_model":
                candidates.append(root.parent / path)
        for candidate in candidates:
            if candidate.exists():
                return candidate
        formatted = ", ".join(str(c) for c in candidates)
        raise FileNotFoundError(f"LAM distill {name} not found. Checked: {formatted}")

    def _load_lam_teacher_for_distill(self, torch_dtype: torch.dtype) -> None:
        lam_root = self.lam_distill_cfg.get("lam_root", None)
        ckpt_path = self._resolve_lam_path(
            self.lam_distill_cfg.get("lam_ckpt_path", None),
            lam_root,
            "lam_ckpt_path",
        )
        yaml_path = self._resolve_lam_path(
            self.lam_distill_cfg.get("lam_yaml_path", None),
            lam_root,
            "lam_yaml_path",
        )
        import_root = self._lam_import_root(lam_root)
        if import_root is not None:
            import_root_str = str(import_root)
            if import_root_str not in sys.path:
                sys.path.insert(0, import_root_str)

        try:
            from latent_action_model.core.lam_model import load_latent_action_model
        except ImportError as exc:
            raise ImportError(
                "Cannot import `latent_action_model.core.lam_model.load_latent_action_model`. "
                "Set `model.lam_distill.lam_root` to the repo containing the "
                "`latent_action_model` package or add it to PYTHONPATH."
            ) from exc

        teacher = load_latent_action_model(str(ckpt_path), str(yaml_path))
        teacher_dtype = self._parse_lam_teacher_dtype(
            self.lam_distill_cfg.get("teacher_dtype", torch_dtype)
        )
        teacher = teacher.to(device=self.device, dtype=teacher_dtype).eval()
        teacher.requires_grad_(False)
        code_dim = int(getattr(teacher, "code_dim", 0) or 0)
        if code_dim != self.dynamics_lam_distill_dim:
            raise ValueError(
                "LAM teacher code_dim mismatch for dynamics LAM distill: "
                f"teacher={code_dim}, expected={self.dynamics_lam_distill_dim}."
            )
        self.lam_teacher = teacher
        logger.info(
            "Loaded frozen LAM teacher for D distill: ckpt=%s yaml=%s dtype=%s",
            ckpt_path,
            yaml_path,
            teacher_dtype,
        )

    def _lam_teacher_num_frames(self) -> int:
        teacher = getattr(self, "lam_teacher", None)
        encoder = getattr(teacher, "encoder", None)
        return int(getattr(encoder, "num_frames", 0) or getattr(teacher, "num_frames", 0) or 2)

    def _prepare_lam_teacher_video(self, raw_video: torch.Tensor) -> torch.Tensor:
        if self.lam_teacher is None:
            raise ValueError("LAM distill teacher is not initialized.")
        return prepare_lawam_teacher_video(
            raw_video,
            self.lam_teacher,
            fallback_device=self.device,
            fallback_dtype=self.torch_dtype,
        )

    def _run_lam_teacher_for_distill(self, raw_video: torch.Tensor) -> torch.Tensor:
        if self.lam_teacher is None:
            raise ValueError("LAM distill teacher is not initialized.")
        return extract_lawam_latent_action(
            self.lam_teacher,
            raw_video,
            latent_dim=self.dynamics_lam_distill_dim,
        )

    def _load_vggt_aggregator(self, ckpt_path: str, dtype: torch.dtype) -> None:
        """Load and freeze the VGGT Aggregator from a checkpoint."""
        try:
            from vggt.models.aggregator import Aggregator
        except ImportError as exc:
            raise ImportError(
                "vggt package is required for readability_geo alignment loss. "
                "Add the vggt repo to PYTHONPATH or install it."
            ) from exc

        aggregator = Aggregator()  # default: img_size=518, embed_dim=1024, depth=24
        raw = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        state_dict = raw.get("model", raw)  # handle {model: state_dict} or bare state_dict
        # Strip "aggregator." prefix if checkpoint was saved from the full VGGT model.
        agg_state = {
            (k[len("aggregator."):] if k.startswith("aggregator.") else k): v
            for k, v in state_dict.items()
            if k.startswith("aggregator.")
        }
        if not agg_state:
            agg_state = state_dict  # checkpoint is already aggregator-only
        missing, unexpected = aggregator.load_state_dict(agg_state, strict=False)
        if missing:
            logger.warning("VGGT aggregator: %d missing keys (e.g. %s)", len(missing), missing[:3])
        if unexpected:
            logger.warning("VGGT aggregator: %d unexpected keys (e.g. %s)", len(unexpected), unexpected[:3])
        for param in aggregator.parameters():
            param.requires_grad_(False)
        self.vggt_aggregator = aggregator.to(dtype=dtype)
        logger.info("Loaded frozen VGGT aggregator from %s", ckpt_path)

    def _vggt_target_hw(self) -> tuple[int, int]:
        patch_embed = getattr(self.vggt_aggregator, "patch_embed", None)
        img_size = getattr(patch_embed, "img_size", 518)
        if isinstance(img_size, int):
            return img_size, img_size
        if isinstance(img_size, (tuple, list)) and len(img_size) == 2:
            return int(img_size[0]), int(img_size[1])
        return 518, 518

    def _prepare_vggt_current_frame_input(self, raw_video: torch.Tensor) -> torch.Tensor:
        """Prepare the current observation frame for the frozen VGGT teacher."""
        if self.vggt_aggregator is None:
            raise ValueError("VGGT aggregator is not initialized.")
        if raw_video.ndim != 5:
            raise ValueError(f"`raw_video` must be [B, 3, T, H, W], got {tuple(raw_video.shape)}.")
        if int(raw_video.shape[1]) != 3:
            raise ValueError(f"`raw_video` channel dimension must be 3, got {raw_video.shape[1]}.")
        if int(raw_video.shape[2]) < 1:
            raise ValueError("`raw_video` must contain at least one frame.")

        # R is current-observation geometry, so only supervise from the condition frame.
        frame = raw_video[:, :, 0].float().mul(0.5).add(0.5).clamp(0.0, 1.0)
        target_h, target_w = self._vggt_target_hw()
        if tuple(frame.shape[-2:]) != (target_h, target_w):
            frame = F.interpolate(frame, size=(target_h, target_w), mode="bilinear", align_corners=False)

        ref = getattr(self.vggt_aggregator, "_resnet_mean", None)
        device = ref.device if isinstance(ref, torch.Tensor) else self.device
        dtype = ref.dtype if isinstance(ref, torch.Tensor) else self.torch_dtype
        return frame.unsqueeze(1).to(device=device, dtype=dtype)

    def _extract_vggt_current_feature(self, raw_video: torch.Tensor) -> torch.Tensor:
        vggt_input = self._prepare_vggt_current_frame_input(raw_video)
        with torch.no_grad():
            agg_tokens_list, _ = self.vggt_aggregator(vggt_input)

        layer_idx = int(self.vggt_intermediate_layer)
        if not -len(agg_tokens_list) <= layer_idx < len(agg_tokens_list):
            raise ValueError(
                f"`vggt_intermediate_layer`={layer_idx} is out of range for "
                f"{len(agg_tokens_list)} VGGT aggregator layers."
            )
        feat = agg_tokens_list[layer_idx]
        if feat is None:
            raise ValueError(
                f"VGGT agg_tokens_list[{layer_idx}] is None; "
                "ensure the layer is in aggregator.cached_layer_indices."
            )
        if feat.ndim != 4 or int(feat.shape[2]) < 1:
            raise ValueError(
                "VGGT aggregator feature must be [B, S, P, D] with at least one token, "
                f"got {tuple(feat.shape)}."
            )
        # Camera token from the current observation sequence. S is 1 for FastWAM videos here.
        return feat[:, :, 0, :].mean(dim=1).to(dtype=self.torch_dtype)

    def _compute_vggt_r_injection(self, raw_video: torch.Tensor) -> torch.Tensor:
        """Compute VGGT hidden-state features to inject as readability register tokens.

        Runs the frozen VGGT aggregator on the current observation frame and projects
        the camera-token hidden state at `vggt_intermediate_layer` into video_hidden_dim space.

        Args:
            raw_video: Raw input video [B, 3, T, H, W], range [-1, 1].

        Returns:
            Injected R tokens [B, r_len, video_hidden_dim], dtype = self.torch_dtype.
        """
        r_len = int(getattr(self.mot, "num_readability_registers", 0))

        if self.vggt_r_inject_proj is None:
            raise ValueError("`vggt_inject_as_readability=True` requires `vggt_r_inject_proj`.")
        vggt_feat = self._extract_vggt_current_feature(raw_video)
        if int(vggt_feat.shape[-1]) != int(self.vggt_r_inject_proj.in_features):
            raise ValueError(
                "VGGT feature dim mismatch for R injection: "
                f"got {vggt_feat.shape[-1]} vs expected {self.vggt_r_inject_proj.in_features}."
            )
        inject_dtype = self.vggt_r_inject_proj.weight.dtype
        inject_device = self.vggt_r_inject_proj.weight.device
        r_feat = self.vggt_r_inject_proj(vggt_feat.to(device=inject_device, dtype=inject_dtype)).to(self.torch_dtype)
        # Broadcast to all r_len slots → [B, r_len, video_hidden_dim]
        return r_feat.unsqueeze(1).expand(-1, r_len, -1)

    def _get_readability_register_tokens(
        self,
        video_tokens: torch.Tensor,
        video_pre: dict[str, Any],
    ) -> torch.Tensor:
        """Extract readability register tokens from MOT output, shape [B, r_len, D]."""
        layout = self._video_register_layout(video_pre)
        if layout is None or int(layout["r_len"]) <= 0:
            raise ValueError(
                "`loss_lambda_readability_geo > 0` requires readability registers "
                "(`model.registers.enabled=true` and `num_readability_tokens > 0`)."
            )
        c_len = int(layout["c_len"])
        r_len = int(layout["r_len"])
        d_len = int(layout["d_len"])
        f_len = int(layout["f_len"])
        expected_len = c_len + r_len + d_len + f_len
        if int(video_tokens.shape[1]) != expected_len:
            raise ValueError(
                "Video output length does not match register layout: "
                f"tokens={video_tokens.shape[1]}, expected={expected_len}."
            )
        r = self._register_slot_slices(layout)["R"]
        return video_tokens[:, r]

    def _compute_readability_geo_loss(
        self,
        video_tokens_mid: Optional[torch.Tensor],
        video_pre: dict[str, Any],
        raw_video: torch.Tensor,
    ) -> torch.Tensor:
        """Cosine-align current-observation R tokens to frozen VGGT hidden geometry.

        Args:
            video_tokens_mid: MOT video tokens captured after `mot_intermediate_layer`,
                              shape [B, seq_len, D].  None when loss is disabled.
            video_pre:        Pre-DIT metadata dict (register_layout).
            raw_video:        Raw input video [B, 3, T, H, W], range [-1, 1].

        Returns:
            Scalar cosine loss in [0, 2].
        """
        if self.loss_lambda_readability_geo <= 0.0:
            return raw_video.new_zeros(())
        if video_tokens_mid is None:
            raise ValueError(
                "readability_geo loss requires `video_tokens_mid`; "
                "`collect_video_intermediate_at` was not set in mot.forward()."
            )

        if self.readability_geo_proj is None or self.vggt_geo_proj is None:
            raise ValueError("readability_geo loss requires initialized projection heads.")

        vggt_current = self._extract_vggt_current_feature(raw_video)
        if int(vggt_current.shape[-1]) != int(self.vggt_geo_proj.in_features):
            raise ValueError(
                "VGGT feature dim mismatch for readability_geo loss: "
                f"got {vggt_current.shape[-1]} vs expected {self.vggt_geo_proj.in_features}."
            )

        # R tokens from the *intermediate* MOT output → pool over r_len → [B, D_mot]
        r_tokens = self._get_readability_register_tokens(video_tokens_mid, video_pre)
        r_global = r_tokens.mean(dim=1)  # [B, D_mot]

        # Project both to shared alignment space and L2-normalise.
        r_dtype = self.readability_geo_proj.weight.dtype
        r_device = self.readability_geo_proj.weight.device
        vggt_dtype = self.vggt_geo_proj.weight.dtype
        vggt_device = self.vggt_geo_proj.weight.device
        z_r = F.normalize(
            self.readability_geo_proj(r_global.to(device=r_device, dtype=r_dtype)).float(),
            dim=-1,
        )  # [B, proj_dim]
        z_vggt = F.normalize(
            self.vggt_geo_proj(vggt_current.to(device=vggt_device, dtype=vggt_dtype)).float().detach(),
            dim=-1,
        )  # [B, proj_dim]

        return (1.0 - (z_r * z_vggt).sum(dim=-1)).mean()

    def _compute_dynamics_geometry_loss(
        self,
        video_tokens: torch.Tensor,
        video_pre: dict[str, Any],
        target_tokens: Optional[torch.Tensor],
        target_mask: Optional[torch.Tensor],
    ) -> torch.Tensor:
        if self.loss_lambda_dynamics_geometry <= 0.0:
            return video_tokens.new_zeros(())
        if self.dynamics_geometry_head is None:
            raise ValueError("Dynamics geometry loss is enabled but `dynamics_geometry_head` is not initialized.")
        if target_tokens is None:
            raise ValueError(
                "`loss.lambda_dynamics_geometry > 0` requires "
                "`sample['dynamics_geometry_tokens']` from the offline MoGe-2 geometry cache."
            )

        pred_tokens = self.dynamics_geometry_head(self._get_dynamics_register_tokens(video_tokens, video_pre))
        if pred_tokens.shape != target_tokens.shape:
            raise ValueError(
                "Dynamics geometry target shape mismatch: "
                f"pred={tuple(pred_tokens.shape)} target={tuple(target_tokens.shape)}."
            )

        loss_token = F.smooth_l1_loss(pred_tokens.float(), target_tokens.float(), reduction="none").mean(dim=-1)
        if target_mask is None:
            return loss_token.mean()
        if target_mask.shape != loss_token.shape:
            raise ValueError(
                "Dynamics geometry mask shape mismatch: "
                f"mask={tuple(target_mask.shape)} loss={tuple(loss_token.shape)}."
            )
        valid = target_mask.to(device=loss_token.device, dtype=loss_token.dtype)
        return (loss_token * valid).sum() / valid.sum().clamp(min=1.0)

    def _compute_dynamics_lam_distill_loss(
        self,
        dynamics_tokens: torch.Tensor,
        raw_video: torch.Tensor,
        context: Optional[torch.Tensor] = None,
        context_mask: Optional[torch.Tensor] = None,
        semantic_context_mask: Optional[torch.Tensor] = None,
        teacher_latent: Optional[torch.Tensor] = None,
        teacher_video: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        self._last_semantic_lam_moe_diagnostics = None
        if self.loss_lambda_dynamics_lam_distill <= 0.0:
            return dynamics_tokens.new_zeros(())
        if self.dynamics_lam_distill_head is None:
            raise ValueError("Dynamics LAM distill loss is enabled but `dynamics_lam_distill_head` is not initialized.")
        teacher_mode = getattr(self, "lawam_teacher_mode", "online")
        if teacher_mode == "online" and self.lam_teacher is None:
            raise ValueError("Dynamics LAM distill loss is enabled but LAM teacher is not initialized.")
        if teacher_mode == "offline_cache" and teacher_latent is None:
            raise ValueError(
                "LaWAM offline cache mode requires `sample['lawam_teacher_latent']`."
            )

        if dynamics_tokens.ndim != 3 or int(dynamics_tokens.shape[1]) <= 0:
            raise ValueError(
                "`dynamics_tokens` must be a non-empty [B,D,H] tensor, "
                f"got {tuple(dynamics_tokens.shape)}."
            )
        d_global = dynamics_tokens.mean(dim=1)
        head_dtype = self.dynamics_lam_distill_head.weight.dtype
        head_device = self.dynamics_lam_distill_head.weight.device
        head_input = d_global.to(device=head_device, dtype=head_dtype)
        head = self.dynamics_lam_distill_head
        if head_device.type == "cuda" and "metax" in torch.__version__ and head_dtype == torch.bfloat16:
            # ZeRO flat-buffer views can be contiguous but not 16-byte aligned.
            # MACA's small BF16 GEMM kernel faults on these views. clone(), unlike
            # contiguous(), allocates aligned storage and preserves autograd.
            weight = head.weight.clone() if head.weight.data_ptr() % 16 else head.weight
            bias = head.bias
            if bias is not None and bias.data_ptr() % 16:
                bias = bias.clone()
            pred_latent = F.linear(head_input, weight, bias)
        else:
            pred_latent = head(head_input)
        dynamics_lam_semantic_moe = getattr(self, "dynamics_lam_semantic_moe", None)
        if dynamics_lam_semantic_moe is not None:
            if context is None or semantic_context_mask is None:
                raise ValueError(
                    "Semantic LA MoE requires `context` and `semantic_context_mask` inputs."
                )
            pred_latent, diagnostics = dynamics_lam_semantic_moe(
                d_global=d_global,
                shared_latent=pred_latent,
                context=context,
                semantic_context_mask=semantic_context_mask,
            )
            self._last_semantic_lam_moe_diagnostics = diagnostics
        else:
            pred_latent = pred_latent.unsqueeze(1)
        if teacher_latent is None:
            if teacher_video is not None:
                if self.lawam_teacher_input_mode != "image_only":
                    raise ValueError("A LaWAM teacher video sidecar requires image_only mode.")
                if (teacher_video.ndim != 5 or teacher_video.shape[1] != 3
                        or teacher_video.shape[:3] != raw_video.shape[:3]
                        or tuple(teacher_video.shape[-2:]) != (224, 224)):
                    raise ValueError("LaWAM teacher video must be [B,3,T,224,224], aligned with student video.")
            elif self.lawam_teacher_input_mode == "image_only":
                teacher_video = raw_video
                if teacher_video.ndim != 5 or tuple(teacher_video.shape[-2:]) != (384, 320):
                    raise ValueError(
                        "Online LaWAM image_only mode expects the RoboTwin composite "
                        "video [B,C,T,384,320] so cam_high can be selected, got "
                        f"{tuple(teacher_video.shape)}."
                    )
                teacher_video = teacher_video[..., :256, :]
            else:
                teacher_video = raw_video
            teacher_latent = self._run_lam_teacher_for_distill(teacher_video)
        teacher_latent = teacher_latent.to(
            device=pred_latent.device,
            dtype=pred_latent.dtype,
        )
        if pred_latent.shape != teacher_latent.shape:
            raise ValueError(
                "Dynamics LAM distill shape mismatch: "
                f"pred={tuple(pred_latent.shape)} teacher={tuple(teacher_latent.shape)}."
            )
        if self.dynamics_lam_distill_loss_type == "mse":
            return F.mse_loss(pred_latent.float(), teacher_latent.float())
        return 1.0 - F.cosine_similarity(pred_latent.float(), teacher_latent.float(), dim=-1).mean()

    @staticmethod
    def _pool_dila_transition_groups(
        latent_actions: torch.Tensor,
        transition_mask: torch.Tensor,
        num_groups: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if latent_actions.ndim != 3:
            raise ValueError(
                f"DiLA latent actions must be [B,T-1,D], got {tuple(latent_actions.shape)}."
            )
        if transition_mask.shape != latent_actions.shape[:2]:
            raise ValueError(
                "DiLA transition mask shape mismatch: "
                f"mask={tuple(transition_mask.shape)}, actions={tuple(latent_actions.shape[:2])}."
            )
        num_groups = int(num_groups)
        if num_groups <= 0:
            raise ValueError(f"DiLA target group count must be positive, got {num_groups}.")

        num_transitions = int(latent_actions.shape[1])
        base_size, remainder = divmod(num_transitions, num_groups)
        targets = []
        group_masks = []
        start = 0
        for group_idx in range(num_groups):
            group_size = base_size + (1 if group_idx < remainder else 0)
            end = start + group_size
            group_actions = latent_actions[:, start:end]
            group_valid = transition_mask[:, start:end]
            if group_size == 0:
                target = latent_actions.new_zeros((latent_actions.shape[0], latent_actions.shape[2]))
                valid_group = transition_mask.new_zeros((transition_mask.shape[0],))
            else:
                weights = group_valid.to(dtype=latent_actions.dtype).unsqueeze(-1)
                target = (group_actions * weights).sum(dim=1) / weights.sum(dim=1).clamp(min=1.0)
                valid_group = group_valid.any(dim=1)
            targets.append(target)
            group_masks.append(valid_group)
            start = end
        return torch.stack(targets, dim=1), torch.stack(group_masks, dim=1)

    def _compute_dynamics_cdlam_distill_loss(
        self,
        video_tokens: Optional[torch.Tensor],
        video_pre: Optional[dict[str, Any]],
        teacher_video: Optional[torch.Tensor],
        teacher_z_mu: Optional[torch.Tensor],
        image_is_pad: Optional[torch.Tensor],
        dynamics_tokens: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        reference_tokens = dynamics_tokens if dynamics_tokens is not None else video_tokens
        if reference_tokens is None:
            raise ValueError("CD-LAM distillation requires resolved dynamics tokens.")
        if float(getattr(self, "loss_lambda_dynamics_cdlam_distill", 0.0)) <= 0.0:
            return reference_tokens.new_zeros(())
        if self.dynamics_lam_distill_head is None:
            raise ValueError("CD-LAM distillation is enabled but the shared 32-D head is missing.")

        has_video = teacher_video is not None
        has_cache = teacher_z_mu is not None
        if self.cdlam_teacher_mode == "online":
            if not has_video or has_cache:
                raise ValueError(
                    "CD-LAM online mode requires only `sample['cdlam_teacher_video']`."
                )
            if self.cdlam_teacher is None:
                raise ValueError("CD-LAM online mode has no initialized teacher adapter.")
            if teacher_video.dtype != torch.uint8 or tuple(teacher_video.shape[1:]) != (
                3,
                9,
                240,
                320,
            ):
                raise ValueError(
                    "`sample['cdlam_teacher_video']` must be uint8 [B,3,9,240,320], "
                    f"got dtype={teacher_video.dtype}, shape={tuple(teacher_video.shape)}."
                )
            with torch.inference_mode():
                z_mu = self.cdlam_teacher(teacher_video).float()
            z_mu = z_mu.clone()
        else:
            if not has_cache or has_video:
                raise ValueError(
                    "CD-LAM offline_cache mode requires only `sample['cdlam_teacher_z_mu']`."
                )
            if self.cdlam_teacher is not None:
                raise ValueError("CD-LAM offline_cache mode must not construct a teacher.")
            z_mu = teacher_z_mu.float()

        if dynamics_tokens is None:
            if video_tokens is None or video_pre is None:
                raise ValueError(
                    "Video-side CD-LAM distillation requires video tokens and preprocessing metadata."
                )
            dynamics_tokens = self._get_dynamics_register_tokens(video_tokens, video_pre)

        batch_size = int(dynamics_tokens.shape[0])
        if tuple(z_mu.shape) != (batch_size, 8, 32):
            raise ValueError(
                "CD-LAM z_mu must be [B,8,32], "
                f"got {tuple(z_mu.shape)} for batch {batch_size}."
            )
        if not torch.isfinite(z_mu).all():
            raise ValueError("CD-LAM z_mu contains NaN/Inf before masking.")
        if image_is_pad is None or tuple(image_is_pad.shape) != (batch_size, 9):
            shape = None if image_is_pad is None else tuple(image_is_pad.shape)
            raise ValueError(f"CD-LAM image padding mask must be [B,9], got {shape}.")

        num_groups = int(getattr(self.mot, "num_dynamics_groups", 0))
        tokens_per_group = int(getattr(self.mot, "dynamics_tokens_per_group", 0))
        if tuple(dynamics_tokens.shape[1:2]) != (num_groups * tokens_per_group,):
            raise ValueError(
                "CD-LAM grouped D output mismatch: "
                f"got {dynamics_tokens.shape[1]}, expected {num_groups}x{tokens_per_group}."
            )
        grouped_d = dynamics_tokens.reshape(
            batch_size, num_groups, tokens_per_group, dynamics_tokens.shape[-1]
        ).mean(dim=2)
        head = self.dynamics_lam_distill_head
        head_input = grouped_d.to(device=head.weight.device, dtype=head.weight.dtype)
        if head.weight.device.type == "cuda" and "metax" in torch.__version__ and head.weight.dtype == torch.bfloat16:
            # ZeRO flat-buffer views may be contiguous but not 16-byte aligned.
            # clone() aligns MACA BF16 GEMM operands while preserving gradients
            # to the original parameters and their ZeRO-managed storage.
            weight = head.weight.clone() if head.weight.data_ptr() % 16 else head.weight
            bias = head.bias
            if bias is not None and bias.data_ptr() % 16:
                bias = bias.clone()
            prediction = F.linear(head_input, weight, bias).float()
        else:
            prediction = head(head_input).float()
        if tuple(prediction.shape) != (batch_size, 4, 32):
            raise ValueError(
                "CD-LAM D prediction must be [B,4,32], "
                f"got {tuple(prediction.shape)}."
            )
        if not torch.isfinite(prediction).all():
            raise ValueError("CD-LAM D prediction contains NaN/Inf before masking.")

        pad = image_is_pad.to(device=z_mu.device, dtype=torch.bool)
        transition_mask = (~pad[:, :-1]) & (~pad[:, 1:])
        group_target, group_mask = self._pool_dila_transition_groups(
            z_mu,
            transition_mask,
            num_groups=4,
        )
        if not torch.isfinite(group_target).all():
            raise ValueError("Pooled CD-LAM targets contain NaN/Inf before masking.")
        group_target = group_target.to(device=prediction.device, dtype=torch.float32)
        group_mask = group_mask.to(device=prediction.device)
        if not bool(group_mask.any().item()):
            return prediction.sum() * 0.0
        loss_group = F.mse_loss(prediction, group_target, reduction="none").mean(dim=-1)
        return loss_group[group_mask].mean()

    def _compute_dynamics_dila_distill_loss(
        self,
        video_tokens: torch.Tensor,
        video_pre: dict[str, Any],
        teacher_video: Optional[torch.Tensor],
        image_is_pad: Optional[torch.Tensor],
    ) -> torch.Tensor:
        if float(getattr(self, "loss_lambda_dynamics_dila_distill", 0.0)) <= 0.0:
            return video_tokens.new_zeros(())
        if self.dynamics_dila_distill_head is None or self.dila_teacher is None:
            raise ValueError("Dynamics DiLA distill loss is enabled but its head/teacher is not initialized.")
        if teacher_video is None:
            raise ValueError(
                "`loss.lambda_dynamics_dila_distill > 0` requires "
                "`sample['dila_teacher_video']` from the main camera."
            )
        if (
            teacher_video.ndim != 5
            or int(teacher_video.shape[1]) != 3
            or tuple(int(size) for size in teacher_video.shape[-2:]) != (224, 224)
        ):
            raise ValueError(
                "`sample['dila_teacher_video']` must be [B,3,T,224,224], "
                f"got {tuple(teacher_video.shape)}."
            )

        num_groups = int(getattr(self.mot, "num_dynamics_groups", 0))
        tokens_per_group = int(getattr(self.mot, "dynamics_tokens_per_group", 0))
        d_tokens = self._get_dynamics_register_tokens(video_tokens, video_pre)
        expected_tokens = num_groups * tokens_per_group
        if int(d_tokens.shape[1]) != expected_tokens:
            raise ValueError(
                "Grouped dynamics output mismatch: "
                f"got {d_tokens.shape[1]} D tokens, expected {num_groups}x{tokens_per_group}."
            )
        grouped_d = d_tokens.reshape(
            d_tokens.shape[0],
            num_groups,
            tokens_per_group,
            d_tokens.shape[2],
        ).mean(dim=2)
        head_dtype = self.dynamics_dila_distill_head.weight.dtype
        head_device = self.dynamics_dila_distill_head.weight.device
        prediction = self.dynamics_dila_distill_head(
            grouped_d.to(device=head_device, dtype=head_dtype)
        ).float()
        if not torch.isfinite(prediction).all():
            raise ValueError("DiLA D prediction contains NaN/Inf before masking.")

        with torch.no_grad():
            latent_actions = self.dila_teacher(teacher_video).float()
        expected_teacher_shape = (
            int(teacher_video.shape[0]),
            int(teacher_video.shape[2]) - 1,
            self.dynamics_dila_distill_dim,
        )
        if tuple(latent_actions.shape) != expected_teacher_shape:
            raise ValueError(
                "DiLA teacher target shape mismatch: "
                f"got {tuple(latent_actions.shape)}, expected {expected_teacher_shape}."
            )
        if not torch.isfinite(latent_actions).all():
            raise ValueError("DiLA teacher target contains NaN/Inf before masking.")
        if image_is_pad is None:
            transition_mask = torch.ones(
                latent_actions.shape[:2],
                dtype=torch.bool,
                device=latent_actions.device,
            )
        else:
            if image_is_pad.shape != teacher_video.shape[:1] + teacher_video.shape[2:3]:
                raise ValueError(
                    "DiLA image padding mask shape mismatch: "
                    f"mask={tuple(image_is_pad.shape)}, video={(teacher_video.shape[0], teacher_video.shape[2])}."
                )
            image_is_pad = image_is_pad.to(device=latent_actions.device, dtype=torch.bool)
            transition_mask = (~image_is_pad[:, :-1]) & (~image_is_pad[:, 1:])
        group_target, group_mask = self._pool_dila_transition_groups(
            latent_actions,
            transition_mask,
            num_groups=num_groups,
        )
        group_target = group_target.to(device=prediction.device)
        group_mask = group_mask.to(device=prediction.device)
        if prediction.shape != group_target.shape:
            raise ValueError(
                "Dynamics DiLA distill shape mismatch: "
                f"pred={tuple(prediction.shape)} teacher={tuple(group_target.shape)}."
            )
        if not torch.isfinite(group_target).all():
            raise ValueError("Pooled DiLA target contains NaN/Inf before masking.")
        if not bool(group_mask.any().item()):
            return prediction.sum() * 0.0
        prediction_valid = F.normalize(prediction[group_mask], dim=-1)
        target_valid = F.normalize(group_target[group_mask], dim=-1)
        return (1.0 - (prediction_valid * target_valid).sum(dim=-1)).mean()

    def _compute_video_loss_per_sample(
        self,
        pred_video: torch.Tensor,
        target_video: torch.Tensor,
        image_is_pad: Optional[torch.Tensor],
        include_initial_video_step: bool,
    ) -> torch.Tensor:
        video_loss_token = F.mse_loss(pred_video.float(), target_video.float(), reduction="none").mean(dim=(1, 3, 4))
        if image_is_pad is None:
            return video_loss_token.mean(dim=1)

        temporal_factor = int(self.vae.temporal_downsample_factor)
        if temporal_factor <= 0:
            raise ValueError(f"`vae.temporal_downsample_factor` must be positive, got {temporal_factor}.")
        if image_is_pad.shape[1] < 1:
            raise ValueError("`image_is_pad` must contain at least one frame.")
        if (image_is_pad.shape[1] - 1) % temporal_factor != 0:
            raise ValueError(
                "Cannot align `image_is_pad` with video latent steps: "
                f"num_frames={image_is_pad.shape[1]}, temporal_downsample_factor={temporal_factor}."
            )

        tail_is_pad = image_is_pad[:, 1:]
        latent_tail_is_pad = tail_is_pad.view(image_is_pad.shape[0], -1, temporal_factor).all(dim=2)
        if include_initial_video_step:
            video_is_pad = torch.cat([image_is_pad[:, :1], latent_tail_is_pad], dim=1)
        else:
            video_is_pad = latent_tail_is_pad

        if video_is_pad.shape[1] != video_loss_token.shape[1]:
            raise ValueError(
                "Video-loss mask shape mismatch: "
                f"mask steps={video_is_pad.shape[1]}, loss steps={video_loss_token.shape[1]}."
            )

        valid = (~video_is_pad).to(device=video_loss_token.device, dtype=video_loss_token.dtype)
        valid_sum = valid.sum(dim=1).clamp(min=1.0)
        return (video_loss_token * valid).sum(dim=1) / valid_sum

    def training_loss(self, sample, tiled: bool = False):
        inputs = self.build_inputs(sample, tiled=tiled)
        input_latents = inputs["input_latents"]
        batch_size = input_latents.shape[0]
        context = inputs["context"]
        context_mask = inputs["context_mask"]
        action = inputs["action"]
        action_is_pad = inputs["action_is_pad"]
        image_is_pad = inputs["image_is_pad"]
        dynamics_geometry_tokens = inputs["dynamics_geometry_tokens"]
        dynamics_geometry_mask = inputs["dynamics_geometry_mask"]

        noise_video = torch.randn_like(input_latents)
        timestep_video = self.train_video_scheduler.sample_training_t(
            batch_size=batch_size,
            device=self.device,
            dtype=input_latents.dtype,
        )
        latents = self.train_video_scheduler.add_noise(input_latents, noise_video, timestep_video)
        target_video = self.train_video_scheduler.training_target(input_latents, noise_video, timestep_video)

        if inputs["first_frame_latents"] is not None:
            latents[:, :, 0:1] = inputs["first_frame_latents"]

        noise_action = torch.randn_like(action)
        timestep_action = self.train_action_scheduler.sample_training_t(
            batch_size=batch_size,
            device=self.device,
            dtype=action.dtype,
        )
        noisy_action = self.train_action_scheduler.add_noise(action, noise_action, timestep_action)
        target_action = self.train_action_scheduler.training_target(action, noise_action, timestep_action)

        video_pre = self.video_expert.pre_dit(
            x=latents,
            timestep=timestep_video,
            context=context,
            context_mask=context_mask,
            # Keep the standard random-t video branch unchanged.  The separate
            # future substrate prefill below is the branch that must omit GT action.
            action=action,
            fuse_vae_embedding_in_latents=inputs["fuse_vae_embedding_in_latents"],
        )
        # Injection ablation: compute VGGT features once and pass as R-token override.
        vggt_r_override = (
            self._compute_vggt_r_injection(sample["video"])
            if self.vggt_inject_as_readability
            else None
        )
        video_pre = self._augment_video_pre_with_registers(
            video_pre,
            vggt_r_override=vggt_r_override,
        )
        video_tokens = video_pre["tokens"]
        action_dynamics_prefix_len = self._action_dynamics_prefix_len()
        action_dynamics_tokens_out = None

        if self.action_reads_future_video_kv:
            first_frame_latents = inputs["first_frame_latents"]
            if first_frame_latents is None:
                raise ValueError(
                    "Single-forward future video K/V training requires image-conditioned "
                    "`first_frame_latents`."
                )
            full_video_attention_mask = self._build_mot_attention_mask(
                video_seq_len=video_tokens.shape[1],
                action_seq_len=int(noisy_action.shape[1]) + action_dynamics_prefix_len,
                video_tokens_per_frame=int(video_pre["meta"]["tokens_per_frame"]),
                device=video_tokens.device,
                register_layout=self._video_register_layout(video_pre),
                dynamics_prefix_len=action_dynamics_prefix_len,
            )
            video_attention_mask = full_video_attention_mask[
                : video_tokens.shape[1], : video_tokens.shape[1]
            ]
            video_tokens_out = self.mot.forward_video(
                video_tokens=video_tokens,
                video_freqs=video_pre["freqs"],
                video_t_mod=video_pre["t_mod"],
                video_context_payload={
                    "context": video_pre["context"],
                    "mask": video_pre["context_mask"],
                },
                video_attention_mask=video_attention_mask,
            )
            pred_video_tokens = self._strip_video_register_tokens(video_tokens_out, video_pre)
            pred_video = self.video_expert.post_dit(pred_video_tokens, video_pre)
            video_intermediate = None

            substrate_latents = self._build_future_video_substrate_latents(
                first_frame_latents,
                input_latents.shape,
                rand_device=input_latents.device,
            )
            prefill_kwargs = {
                "latents_video": substrate_latents,
                "action_seq_len": int(noisy_action.shape[1]) + action_dynamics_prefix_len,
                "context": (
                    context.detach()
                    if getattr(self, "dynamics_placement", "video") == "action"
                    else context
                ),
                "context_mask": context_mask,
                "fuse_vae_embedding_in_latents": inputs["fuse_vae_embedding_in_latents"],
                "dynamics_prefix_len": action_dynamics_prefix_len,
            }
            if self.stopgrad_video_kv_for_action:
                with torch.no_grad():
                    future_context = self._prefill_future_video_kv(**prefill_kwargs)
            else:
                future_context = self._prefill_future_video_kv(**prefill_kwargs)

            action_predict_kwargs = {
                "latents_action": noisy_action,
                "timestep_action": timestep_action,
                "context": context,
                "context_mask": context_mask,
                "video_kv_cache": future_context["video_kv_cache"],
                "attention_mask": future_context["attention_mask"],
                "video_seq_len": future_context["video_seq_len"],
                "trace_video_seq_len": self._spatial_trace_video_seq_len(
                    future_context.get("register_layout"),
                    future_context["video_seq_len"],
                ),
            }
            if action_dynamics_prefix_len > 0:
                action_prediction = self._predict_action_noise_with_cache_core(
                    **action_predict_kwargs
                )
                pred_action = action_prediction.action
                action_dynamics_tokens_out = action_prediction.dynamics_tokens
            else:
                pred_action = self._predict_action_noise_with_cache(**action_predict_kwargs)
        else:
            action_pre = self.action_expert.pre_dit(
                action_tokens=noisy_action,
                timestep=timestep_action,
                context=context,
                context_mask=context_mask,
            )
            action_tokens = action_pre["tokens"]
            attention_mask = self._build_mot_attention_mask(
                video_seq_len=video_tokens.shape[1],
                action_seq_len=action_tokens.shape[1],
                video_tokens_per_frame=int(video_pre["meta"]["tokens_per_frame"]),
                device=video_tokens.device,
                register_layout=self._video_register_layout(video_pre),
            )
            tokens_out = self.mot(
                embeds_all={
                    "video": video_tokens,
                    "action": action_tokens,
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
                stopgrad_video_kv_for_action=self.stopgrad_video_kv_for_action,
                collect_video_intermediate_at=(
                    self.mot_intermediate_layer if self.loss_lambda_readability_geo > 0.0 else None
                ),
            )
            video_tokens_out = tokens_out["video"]
            pred_video_tokens = self._strip_video_register_tokens(video_tokens_out, video_pre)
            pred_video = self.video_expert.post_dit(pred_video_tokens, video_pre)
            # Pop the intermediate snapshot before it leaks into downstream logic.
            video_intermediate = tokens_out.pop("video_intermediate", None)
            pred_action = self.action_expert.post_dit(tokens_out["action"], action_pre)

        loss_dynamics_geometry = self._compute_dynamics_geometry_loss(
            video_tokens=video_tokens_out,
            video_pre=video_pre,
            target_tokens=dynamics_geometry_tokens,
            target_mask=dynamics_geometry_mask,
        )
        loss_dynamics_lam_distill = pred_action.new_zeros(())
        if self.loss_lambda_dynamics_lam_distill > 0.0:
            dynamics_tokens_out = (
                self._get_dynamics_register_tokens(video_tokens_out, video_pre)
                if getattr(self, "dynamics_placement", "video") == "video"
                else action_dynamics_tokens_out
            )
            if dynamics_tokens_out is None:
                raise ValueError("Action-side LA loss requires final cached Action dynamics tokens.")
            loss_dynamics_lam_distill = self._compute_dynamics_lam_distill_loss(
                dynamics_tokens=dynamics_tokens_out,
                raw_video=sample["video"],
                teacher_latent=sample.get("lawam_teacher_latent", None),
                teacher_video=sample.get("lawam_teacher_video", None),
                context=(
                    inputs["context"].detach()
                    if getattr(self, "dynamics_placement", "video") == "action"
                    else inputs["context"]
                ),
                context_mask=inputs["context_mask"],
                semantic_context_mask=inputs["semantic_context_mask"],
            )
        cdlam_dynamics_tokens = (
            action_dynamics_tokens_out
            if getattr(self, "dynamics_placement", "video") == "action"
            else None
        )
        if (
            float(getattr(self, "loss_lambda_dynamics_cdlam_distill", 0.0)) > 0.0
            and cdlam_dynamics_tokens is None
        ):
            raise ValueError("Action-side CD-LAM loss requires final cached Action dynamics tokens.")
        loss_dynamics_cdlam_distill = self._compute_dynamics_cdlam_distill_loss(
            video_tokens=video_tokens_out,
            video_pre=video_pre,
            teacher_video=sample.get("cdlam_teacher_video", None),
            teacher_z_mu=sample.get("cdlam_teacher_z_mu", None),
            image_is_pad=image_is_pad,
            dynamics_tokens=cdlam_dynamics_tokens,
        )
        loss_dynamics_dila_distill = self._compute_dynamics_dila_distill_loss(
            video_tokens=video_tokens_out,
            video_pre=video_pre,
            teacher_video=sample.get("dila_teacher_video", None),
            image_is_pad=image_is_pad,
        )
        loss_readability_geo = self._compute_readability_geo_loss(
            video_tokens_mid=video_intermediate,
            video_pre=video_pre,
            raw_video=sample["video"],
        )

        include_initial_video_step = inputs["first_frame_latents"] is None
        if inputs["first_frame_latents"] is not None:
            pred_video = pred_video[:, :, 1:]
            target_video = target_video[:, :, 1:]

        loss_video_per_sample = self._compute_video_loss_per_sample(
            pred_video=pred_video,
            target_video=target_video,
            image_is_pad=image_is_pad,
            include_initial_video_step=include_initial_video_step,
        )
        video_weight = self.train_video_scheduler.training_weight(timestep_video).to(
            loss_video_per_sample.device, dtype=loss_video_per_sample.dtype
        )
        loss_video = (loss_video_per_sample * video_weight).mean()

        action_loss_token = F.mse_loss(pred_action.float(), target_action.float(), reduction="none").mean(dim=2) # [B, T]
        if action_is_pad is not None:
            valid = (~action_is_pad).to(device=action_loss_token.device, dtype=action_loss_token.dtype)
            valid_sum = valid.sum(dim=1).clamp(min=1.0)
            action_loss_per_sample = (action_loss_token * valid).sum(dim=1) / valid_sum
        else:
            action_loss_per_sample = action_loss_token.mean(dim=1)

        action_weight = self.train_action_scheduler.training_weight(timestep_action).to(
            action_loss_per_sample.device, dtype=action_loss_per_sample.dtype
        )
        loss_action = (action_loss_per_sample * action_weight).mean()

        loss_total = (
            self.loss_lambda_video * loss_video
            + self.loss_lambda_action * loss_action
            + self.loss_lambda_dynamics_geometry * loss_dynamics_geometry
            + self.loss_lambda_dynamics_lam_distill * loss_dynamics_lam_distill
            + float(getattr(self, "loss_lambda_dynamics_cdlam_distill", 0.0))
            * loss_dynamics_cdlam_distill
            + float(getattr(self, "loss_lambda_dynamics_dila_distill", 0.0))
            * loss_dynamics_dila_distill
            + self.loss_lambda_readability_geo * loss_readability_geo
        )
        loss_dict = {
            "loss_video": self.loss_lambda_video * float(loss_video.detach().item()),
            "loss_action": self.loss_lambda_action * float(loss_action.detach().item()),
        }
        if self.loss_lambda_dynamics_geometry > 0.0:
            loss_dict["loss_dynamics_geometry"] = (
                self.loss_lambda_dynamics_geometry * float(loss_dynamics_geometry.detach().item())
            )
        if self.loss_lambda_dynamics_lam_distill > 0.0:
            loss_dict["loss_dynamics_lam_distill"] = (
                self.loss_lambda_dynamics_lam_distill * float(loss_dynamics_lam_distill.detach().item())
            )
        moe_diagnostics = getattr(self, "_last_semantic_lam_moe_diagnostics", None)
        if moe_diagnostics is not None:
            router_weights = moe_diagnostics["router_weights"].detach().float()
            router_argmax = moe_diagnostics["router_argmax"].detach()
            argmax_frequency = F.one_hot(
                router_argmax,
                num_classes=self.dynamics_lam_semantic_moe.num_experts,
            ).float().mean(dim=0)
            shared_norm = moe_diagnostics["shared_latent"].detach().float().norm(dim=-1).clamp_min(1.0e-6)
            residual_norm = moe_diagnostics["residual_latent"].detach().float().norm(dim=-1)
            scale = moe_diagnostics["scale"].detach().float()
            loss_dict["lam_moe_router_entropy"] = float(
                moe_diagnostics["router_entropy"].detach().float().mean().item()
            )
            loss_dict["lam_moe_residual_norm_ratio"] = float(
                (residual_norm / shared_norm).mean().item()
            )
            loss_dict["lam_moe_scale_mean"] = float(scale.mean().item())
            loss_dict["lam_moe_scale_p50"] = float(torch.quantile(scale, 0.50).item())
            loss_dict["lam_moe_scale_p90"] = float(torch.quantile(scale, 0.90).item())
            loss_dict["lam_moe_scale_p99"] = float(torch.quantile(scale, 0.99).item())
            for expert_idx in range(self.dynamics_lam_semantic_moe.num_experts):
                loss_dict[f"lam_moe_router_weight_{expert_idx}"] = float(
                    router_weights[:, expert_idx].mean().item()
                )
                loss_dict[f"lam_moe_router_argmax_{expert_idx}"] = float(
                    argmax_frequency[expert_idx].item()
                )
        if float(getattr(self, "loss_lambda_dynamics_cdlam_distill", 0.0)) > 0.0:
            loss_dict["loss_dynamics_cdlam_distill"] = (
                self.loss_lambda_dynamics_cdlam_distill
                * float(loss_dynamics_cdlam_distill.detach().item())
            )
        if float(getattr(self, "loss_lambda_dynamics_dila_distill", 0.0)) > 0.0:
            loss_dict["loss_dynamics_dila_distill"] = (
                self.loss_lambda_dynamics_dila_distill
                * float(loss_dynamics_dila_distill.detach().item())
            )
        if self.loss_lambda_readability_geo > 0.0:
            loss_dict["loss_readability_geo"] = (
                self.loss_lambda_readability_geo * float(loss_readability_geo.detach().item())
            )
        return loss_total, loss_dict

    @torch.no_grad()
    def _predict_joint_noise(
        self,
        latents_video: torch.Tensor,
        latents_action: torch.Tensor,
        timestep_video: torch.Tensor,
        timestep_action: torch.Tensor,
        context: torch.Tensor,
        context_mask: torch.Tensor,
        fuse_vae_embedding_in_latents: bool,
        gt_action: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if getattr(self, "dynamics_placement", "video") == "action":
            raise ValueError(
                "Action-side dynamics placement requires cached Action inference; "
                "joint Video+Action denoising is unsupported."
            )
        video_pre = self.video_expert.pre_dit(
            x=latents_video,
            timestep=timestep_video,
            context=context,
            context_mask=context_mask,
            action=gt_action,
            fuse_vae_embedding_in_latents=fuse_vae_embedding_in_latents,
        )
        video_pre = self._augment_video_pre_with_registers(video_pre)
        action_pre = self.action_expert.pre_dit(
            action_tokens=latents_action,
            timestep=timestep_action,
            context=context,
            context_mask=context_mask,
        )

        attention_mask = self._build_mot_attention_mask(
            video_seq_len=video_pre["tokens"].shape[1],
            action_seq_len=action_pre["tokens"].shape[1],
            video_tokens_per_frame=int(video_pre["meta"]["tokens_per_frame"]),
            device=video_pre["tokens"].device,
            register_layout=self._video_register_layout(video_pre),
        )

        tokens_out = self.mot(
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
        )

        pred_video_tokens = self._strip_video_register_tokens(tokens_out["video"], video_pre)
        pred_video = self.video_expert.post_dit(pred_video_tokens, video_pre)
        pred_action = self.action_expert.post_dit(tokens_out["action"], action_pre)
        return pred_video, pred_action

    @torch.no_grad()
    def _predict_action_noise(
        self,
        first_frame_latents: torch.Tensor,
        latents_action: torch.Tensor,
        timestep_action: torch.Tensor,
        context: torch.Tensor,
        context_mask: torch.Tensor,
        fuse_vae_embedding_in_latents: bool,
    ) -> torch.Tensor:
        if getattr(self, "dynamics_placement", "video") == "action":
            raise ValueError(
                "Action-side dynamics placement requires the cached Future-KV Action path."
            )
        timestep_video = torch.zeros_like(timestep_action, dtype=first_frame_latents.dtype, device=self.device)
        video_pre = self.video_expert.pre_dit(
            x=first_frame_latents,
            timestep=timestep_video,
            context=context,
            context_mask=context_mask,
            action=None,
            fuse_vae_embedding_in_latents=fuse_vae_embedding_in_latents,
        )
        video_pre = self._augment_video_pre_with_registers(video_pre)
        action_pre = self.action_expert.pre_dit(
            action_tokens=latents_action,
            timestep=timestep_action,
            context=context,
            context_mask=context_mask,
        )

        attention_mask = self._build_mot_attention_mask(
            video_seq_len=video_pre["tokens"].shape[1],
            action_seq_len=action_pre["tokens"].shape[1],
            video_tokens_per_frame=int(video_pre["meta"]["tokens_per_frame"]),
            device=video_pre["tokens"].device,
            register_layout=self._video_register_layout(video_pre),
        )
        tokens_out = self.mot(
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
        )
        pred_action = self.action_expert.post_dit(tokens_out["action"], action_pre)
        return pred_action

    def _predict_action_noise_with_cache_core(
        self,
        latents_action: torch.Tensor,
        timestep_action: torch.Tensor,
        context: torch.Tensor,
        context_mask: torch.Tensor,
        video_kv_cache: list[dict[str, torch.Tensor]],
        attention_mask: torch.Tensor,
        video_seq_len: int,
        trace_video_seq_len: Optional[int] = None,
        attention_tracer: Optional[Any] = None,
        action_branch: Optional[nn.Module] = None,
    ) -> CachedActionPrediction:
        """Predict logical A tokens; reinitialize any physical D prefix for this call."""
        dynamics_prefix_len = self._action_dynamics_prefix_len()
        if dynamics_prefix_len > 0 and action_branch is not None:
            raise ValueError("Action-side dynamics placement does not support alternate Action branches.")
        if action_branch is None:
            action_frontend = self.action_expert
            action_block_expert = None
        else:
            action_frontend = action_branch
            action_block_expert = action_branch
        action_pre = action_frontend.pre_dit(
            action_tokens=latents_action,
            timestep=timestep_action,
            context=context,
            context_mask=context_mask,
        )
        logical_action_len = int(action_pre["tokens"].shape[1])
        logical_action_context_mask = action_pre["context_mask"]
        dynamics_context_payload = None
        if dynamics_prefix_len > 0:
            dynamics_tokens = self._action_dynamics_input_tokens(
                batch_size=action_pre["tokens"].shape[0],
                device=action_pre["tokens"].device,
                dtype=action_pre["tokens"].dtype,
            )
            action_pre["tokens"] = torch.cat([dynamics_tokens, action_pre["tokens"]], dim=1)
            zero_freqs = action_pre["freqs"].new_ones(
                (dynamics_prefix_len, *action_pre["freqs"].shape[1:])
            )
            action_pre["freqs"] = torch.cat([zero_freqs, action_pre["freqs"]], dim=0)
            action_mask = logical_action_context_mask
            dynamics_mask = action_mask[:, :1].expand(-1, dynamics_prefix_len, -1)
            detached_context = action_frontend.text_embedding(context.detach())
            dynamics_context_payload = {
                "context": detached_context,
                "mask": dynamics_mask,
            }
        action_tokens = self.mot.forward_action_with_video_cache(
            action_tokens=action_pre["tokens"],
            action_freqs=action_pre["freqs"],
            action_t_mod=action_pre["t_mod"],
            action_context_payload={
                "context": action_pre["context"],
                "mask": logical_action_context_mask,
            },
            video_kv_cache=video_kv_cache,
            attention_mask=attention_mask,
            video_seq_len=video_seq_len,
            trace_video_seq_len=trace_video_seq_len,
            attention_tracer=attention_tracer,
            action_expert=action_block_expert,
            dynamics_prefix_len=dynamics_prefix_len,
            dynamics_context_payload=dynamics_context_payload,
            detach_video_kv_for_dynamics=bool(
                getattr(self, "detach_video_kv_for_dynamics", True)
            ),
        )
        final_dynamics = (
            action_tokens[:, :dynamics_prefix_len] if dynamics_prefix_len > 0 else None
        )
        action_tokens = action_tokens[:, dynamics_prefix_len : dynamics_prefix_len + logical_action_len]
        return CachedActionPrediction(
            action=action_frontend.post_dit(action_tokens, action_pre),
            dynamics_tokens=final_dynamics,
        )

    def _predict_action_noise_with_cache(self, *args, **kwargs) -> torch.Tensor:
        return self._predict_action_noise_with_cache_core(*args, **kwargs).action

    @torch.no_grad()
    def _rollout_action_with_cache(
        self,
        *,
        latents_action: torch.Tensor,
        context: torch.Tensor,
        context_mask: torch.Tensor,
        video_kv_cache: list[dict[str, torch.Tensor]],
        attention_mask: torch.Tensor,
        video_seq_len: int,
        trace_video_seq_len: Optional[int],
        action_branch: Optional[nn.Module],
        sigma_nodes: Optional[torch.Tensor] = None,
        inference_schedule: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
        attention_tracer: Optional[Any] = None,
    ) -> torch.Tensor:
        """Roll action latents using a supplied branch and already-prefilled cache."""
        if (sigma_nodes is None) == (inference_schedule is None):
            raise ValueError("Provide exactly one of `sigma_nodes` or `inference_schedule`.")
        if inference_schedule is None:
            infer_timesteps, infer_deltas = self.infer_action_scheduler.build_schedule_from_sigma_nodes(
                sigma_nodes.to(device=self.device, dtype=torch.float32)
            )
        else:
            infer_timesteps, infer_deltas = inference_schedule
        for step_idx, (step_t, step_delta) in enumerate(zip(infer_timesteps, infer_deltas)):
            timestep_action = step_t.unsqueeze(0).to(dtype=latents_action.dtype, device=self.device)
            if attention_tracer is not None and hasattr(attention_tracer, "start_denoise_step"):
                attention_tracer.start_denoise_step(
                    step_idx,
                    timestep=float(step_t.detach().to(device="cpu", dtype=torch.float32).item()),
                )
            velocity = self._predict_action_noise_with_cache(
                latents_action=latents_action,
                timestep_action=timestep_action,
                context=context,
                context_mask=context_mask,
                video_kv_cache=video_kv_cache,
                attention_mask=attention_mask,
                video_seq_len=video_seq_len,
                trace_video_seq_len=trace_video_seq_len,
                attention_tracer=attention_tracer,
                action_branch=action_branch,
            )
            latents_action = self.infer_action_scheduler.step(velocity, step_delta, latents_action)
            if attention_tracer is not None and hasattr(attention_tracer, "finish_denoise_step"):
                attention_tracer.finish_denoise_step()
        return latents_action

    @torch.no_grad()
    def infer_joint(
        self,
        prompt: Optional[str],
        input_image: torch.Tensor,
        num_video_frames: int,
        action_horizon: int,
        action: Optional[torch.Tensor] = None, # NOTE: this is gt action for conditioning videos, not for action expert
        proprio: Optional[torch.Tensor] = None,
        context: Optional[torch.Tensor] = None,
        context_mask: Optional[torch.Tensor] = None,
        negative_prompt: Optional[str] = None,
        text_cfg_scale: float = 1.0,
        num_inference_steps: int = 20,
        sigma_shift: Optional[float] = None,
        seed: Optional[int] = None,
        rand_device: str = "cpu",
        tiled: bool = False,
        test_action_with_infer_action: bool = True,
    ) -> dict[str, Any]:
        if getattr(self, "dynamics_placement", "video") == "action":
            raise ValueError(
                "`infer_joint` is unsupported for action-side dynamics; use `infer_action` "
                "for Action generation and the Video path independently."
            )
        self.eval()
        if test_action_with_infer_action:
            if seed is None:
                raise ValueError("`test_action_with_infer_action=True` requires non-null `seed`.")
            action_only_out = self.infer_action(
                prompt=prompt,
                input_image=input_image.clone(),
                action_horizon=action_horizon,
                context=context.clone() if context is not None else None,
                context_mask=context_mask.clone() if context_mask is not None else None,
                num_inference_steps=num_inference_steps,
                sigma_shift=sigma_shift,
                seed=seed,
                rand_device=rand_device,
                tiled=tiled,
                proprio=proprio.clone() if proprio is not None else None,
                num_video_frames=num_video_frames,
            )["action"]
        
        if input_image.ndim == 3:
            input_image = input_image.unsqueeze(0)
        if input_image.ndim != 4 or input_image.shape[0] != 1 or input_image.shape[1] != 3:
            raise ValueError(
                f"`input_image` must have shape [1,3,H,W] or [3,H,W], got {tuple(input_image.shape)}"
            )
        _, _, height, width = input_image.shape
        checked_h, checked_w, checked_t = self._check_resize_height_width(height, width, num_video_frames)
        if (checked_h, checked_w) != (height, width):
            raise ValueError(
                f"`input_image` must be resized before infer, expected multiples of 16 but got HxW=({height},{width})"
            )
        if checked_t != num_video_frames:
            raise ValueError(
                f"`num_video_frames` must satisfy T % 4 == 1, got {num_video_frames}"
            )
        if action is not None:
            if action.ndim == 2:
                action = action.unsqueeze(0)
            if action.ndim != 3 or action.shape[0] != 1 or action.shape[1] != action_horizon:
                # NOTE: This enforces action condition to have the same shape as action horizon to predict, which may be unnecessary
                raise ValueError(
                    f"`action` must have shape [1, T, a_dim] or [T, a_dim], got {tuple(action.shape)} with action_horizon={action_horizon}"
                )
            action = action.to(device=self.device, dtype=self.torch_dtype)
        if proprio is not None:
            if self.proprio_dim is None:
                raise ValueError("`proprio` was provided but `proprio_dim=None` so `proprio_encoder` is disabled.")
            if proprio.ndim == 1:
                proprio = proprio.unsqueeze(0)
            elif proprio.ndim == 2 and proprio.shape[0] == 1:
                pass
            else:
                raise ValueError(f"`proprio` must be [D] or [1,D], got shape {tuple(proprio.shape)}")
            if proprio.shape[1] != self.proprio_dim:
                raise ValueError(f"`proprio` last dim must be {self.proprio_dim}, got {proprio.shape[1]}")
            proprio = proprio.to(device=self.device, dtype=self.torch_dtype)

        latent_t = (num_video_frames - 1) // self.vae.temporal_downsample_factor + 1
        latent_h = height // self.vae.upsampling_factor
        latent_w = width // self.vae.upsampling_factor

        video_generator = None if seed is None else torch.Generator(device=rand_device).manual_seed(seed)
        action_generator = None if seed is None else torch.Generator(device=rand_device).manual_seed(seed)
        latents_video = torch.randn(
            (1, self.vae.model.z_dim, latent_t, latent_h, latent_w),
            generator=video_generator,
            device=rand_device,
            dtype=torch.float32,
        ).to(device=self.device, dtype=self.torch_dtype)
        latents_action = torch.randn(
            (1, action_horizon, self.action_expert.action_dim),
            generator=action_generator,
            device=rand_device,
            dtype=torch.float32,
        ).to(device=self.device, dtype=self.torch_dtype)

        input_image = input_image.to(device=self.device, dtype=self.torch_dtype)
        first_frame_latents = self._encode_input_image_latents_tensor(input_image=input_image, tiled=tiled)
        latents_video[:, :, 0:1] = first_frame_latents.clone()
        fuse_flag = bool(getattr(self.video_expert, "fuse_vae_embedding_in_latents", False))

        use_prompt = prompt is not None
        use_context = context is not None or context_mask is not None
        if use_prompt and use_context:
            raise ValueError("`prompt` and `context/context_mask` are mutually exclusive.")
        if not use_prompt and not use_context:
            raise ValueError("Either `prompt` or both `context/context_mask` must be provided.")

        if use_prompt:
            context, context_mask = self.encode_prompt(prompt)
        else:
            if context is None or context_mask is None:
                raise ValueError("`context` and `context_mask` must be both provided together.")
            if context.ndim == 2:
                context = context.unsqueeze(0)
            if context_mask.ndim == 1:
                context_mask = context_mask.unsqueeze(0)
            if context.ndim != 3 or context_mask.ndim != 2:
                raise ValueError(
                    f"`context/context_mask` must be [B,L,D]/[B,L], got {tuple(context.shape)} and {tuple(context_mask.shape)}"
                )
            context = context.to(device=self.device, dtype=self.torch_dtype, non_blocking=True)
            context_mask = context_mask.to(device=self.device, dtype=torch.bool, non_blocking=True)
        if proprio is not None:
            context, context_mask = self._append_proprio_to_context(
                context=context,
                context_mask=context_mask,
                proprio=proprio,
            )

        infer_timesteps_video, infer_deltas_video = self.infer_video_scheduler.build_inference_schedule(
            num_inference_steps=num_inference_steps,
            device=self.device,
            dtype=latents_video.dtype,
            shift_override=sigma_shift,
        )
        infer_timesteps_action, infer_deltas_action = self.infer_action_scheduler.build_inference_schedule(
            num_inference_steps=num_inference_steps,
            device=self.device,
            dtype=latents_action.dtype,
            shift_override=sigma_shift,
        )
        for step_t_video, step_delta_video, step_t_action, step_delta_action in zip(
            infer_timesteps_video,
            infer_deltas_video,
            infer_timesteps_action,
            infer_deltas_action,
        ):
            timestep_video = step_t_video.unsqueeze(0).to(dtype=latents_video.dtype, device=self.device)
            timestep_action = step_t_action.unsqueeze(0).to(dtype=latents_action.dtype, device=self.device)

            pred_video_posi, pred_action_posi = self._predict_joint_noise(
                latents_video=latents_video,
                latents_action=latents_action,
                timestep_video=timestep_video,
                timestep_action=timestep_action,
                context=context,
                context_mask=context_mask,
                fuse_vae_embedding_in_latents=fuse_flag,
                gt_action=action,
            )
            pred_video = pred_video_posi
            pred_action = pred_action_posi

            latents_video = self.infer_video_scheduler.step(pred_video, step_delta_video, latents_video)
            latents_action = self.infer_action_scheduler.step(pred_action, step_delta_action, latents_action)
            latents_video[:, :, 0:1] = first_frame_latents.clone()

        action_out = latents_action[0].detach().to(device="cpu", dtype=torch.float32)
        if test_action_with_infer_action:
            if not torch.allclose(action_out, action_only_out, atol=1e-2, rtol=1e-2):
                max_abs_diff = (action_out - action_only_out).abs().max().item()
                logger.warning(
                    f"Action from infer_joint and infer_action differ with max abs diff {max_abs_diff:.6f}. "
                )

        return {
            "video": self._decode_latents(latents_video, tiled=tiled),
            "action": action_out,
        }

    @torch.no_grad()
    def _infer_action_with_branch(
        self,
        prompt: Optional[str],
        input_image: torch.Tensor,
        action_horizon: int,
        proprio: Optional[torch.Tensor] = None,
        context: Optional[torch.Tensor] = None,
        context_mask: Optional[torch.Tensor] = None,
        negative_prompt: Optional[str] = None,
        text_cfg_scale: float = 1.0,
        num_inference_steps: int = 20,
        sigma_shift: Optional[float] = None,
        seed: Optional[int] = None,
        rand_device: str = "cpu",
        tiled: bool = False,
        # d260614 / kv_intervention_wan22_libero_h1_probe
        # Optional inference-only mechanism probe config. None preserves normal FastWAM behavior.
        kv_intervention: Optional[dict[str, Any]] = None,
        attention_tracer: Optional[Any] = None,
        video_kv_cache_source_image: Optional[torch.Tensor] = None,
        video_kv_cache_source_label: Optional[str] = None,
        num_video_frames: Optional[int] = None,
        student_anchor_indices: Optional[Sequence[int]] = None,
        student_anchor_reference_steps: int = 10,
        cache_override: CacheOverrideInput = None,
        probe: Optional[Any] = None,
        action_branch: Optional[nn.Module] = None,
        sigma_nodes_override: Optional[torch.Tensor] = None,
    ) -> dict[str, Any]:
        self.eval()
        dynamics_prefix_len = self._action_dynamics_prefix_len()
        if dynamics_prefix_len > 0 and action_branch is not None:
            raise ValueError(
                "Action-side dynamics placement does not support alternate Action branches."
            )
        if kv_intervention is not None and cache_override is not None:
            raise ValueError("`kv_intervention` and `cache_override` are mutually exclusive.")
        if str(getattr(self.video_expert, "video_attention_mask_mode", "")) != "first_frame_causal":
            raise ValueError(
                "`infer_action` requires `video_attention_mask_mode='first_frame_causal'`."
            )

        if input_image.ndim == 3:
            input_image = input_image.unsqueeze(0)
        if input_image.ndim != 4 or input_image.shape[0] != 1 or input_image.shape[1] != 3:
            raise ValueError(
                f"`input_image` must have shape [1,3,H,W] or [3,H,W], got {tuple(input_image.shape)}"
            )
        _, _, height, width = input_image.shape
        if height % 16 != 0 or width % 16 != 0:
            raise ValueError(
                f"`input_image` must be resized before infer, expected multiples of 16 but got HxW=({height},{width})"
            )
        if self.action_reads_future_video_kv:
            if num_video_frames is None:
                raise ValueError(
                    "`num_video_frames` is required when `action_reads_future_video_kv=true`."
                )
            if isinstance(num_video_frames, bool) or not isinstance(num_video_frames, Integral):
                raise ValueError(
                    "`num_video_frames` must be an integer when `action_reads_future_video_kv=true`, "
                    f"got {num_video_frames!r}."
                )
            num_video_frames = int(num_video_frames)
            if num_video_frames <= 1:
                raise ValueError(
                    "Single-forward future video K/V requires `num_video_frames > 1`, "
                    f"got {num_video_frames}."
                )
            checked_h, checked_w, checked_t = self._check_resize_height_width(
                height,
                width,
                num_video_frames,
            )
            if (checked_h, checked_w) != (height, width) or checked_t != num_video_frames:
                raise ValueError(
                    "Single-forward future video K/V requires spatial multiples of 16 and "
                    f"`num_video_frames % 4 == 1`, got HxW=({height},{width}), "
                    f"T={num_video_frames}."
                )
        if proprio is not None:
            if self.proprio_dim is None:
                raise ValueError("`proprio` was provided but `proprio_dim=None` so `proprio_encoder` is disabled.")
            if proprio.ndim == 1:
                proprio = proprio.unsqueeze(0)
            elif proprio.ndim == 2 and proprio.shape[0] == 1:
                pass
            else:
                raise ValueError(f"`proprio` must be [D] or [1,D], got shape {tuple(proprio.shape)}")
            if proprio.shape[1] != self.proprio_dim:
                raise ValueError(f"`proprio` last dim must be {self.proprio_dim}, got {proprio.shape[1]}")
            proprio = proprio.to(device=self.device, dtype=self.torch_dtype)

        generator = None if seed is None else torch.Generator(device=rand_device).manual_seed(seed)
        latents_action = torch.randn(
            (1, action_horizon, self.action_expert.action_dim),
            generator=generator,
            device=rand_device,
            dtype=torch.float32,
        ).to(device=self.device, dtype=self.torch_dtype)

        input_image = input_image.to(device=self.device, dtype=self.torch_dtype)
        first_frame_latents = self._encode_input_image_latents_tensor(input_image=input_image, tiled=tiled)
        fuse_flag = bool(getattr(self.video_expert, "fuse_vae_embedding_in_latents", False))

        use_prompt = prompt is not None
        use_context = context is not None or context_mask is not None
        if use_prompt and use_context:
            raise ValueError("`prompt` and `context/context_mask` are mutually exclusive.")
        if not use_prompt and not use_context:
            raise ValueError("Either `prompt` or both `context/context_mask` must be provided.")

        if use_prompt:
            context, context_mask = self.encode_prompt(prompt)
        else:
            if context is None or context_mask is None:
                raise ValueError("`context` and `context_mask` must be both provided together.")
            if context.ndim == 2:
                context = context.unsqueeze(0)
            if context_mask.ndim == 1:
                context_mask = context_mask.unsqueeze(0)
            if context.ndim != 3 or context_mask.ndim != 2:
                raise ValueError(
                    f"`context/context_mask` must be [B,L,D]/[B,L], got {tuple(context.shape)} and {tuple(context_mask.shape)}"
                )
            context = context.to(device=self.device, dtype=self.torch_dtype, non_blocking=True)
            context_mask = context_mask.to(device=self.device, dtype=torch.bool, non_blocking=True)
        if proprio is not None:
            context, context_mask = self._append_proprio_to_context(
                context=context,
                context_mask=context_mask,
                proprio=proprio,
            )

        kv_source_latents = first_frame_latents
        kv_source_label = "input" if video_kv_cache_source_label is None else str(video_kv_cache_source_label)
        if video_kv_cache_source_image is not None:
            source_image = video_kv_cache_source_image
            if source_image.ndim == 3:
                source_image = source_image.unsqueeze(0)
            if source_image.shape != input_image.shape:
                raise ValueError(
                    "`video_kv_cache_source_image` shape must match `input_image`, got "
                    f"{tuple(source_image.shape)} vs {tuple(input_image.shape)}."
                )
            source_image = source_image.to(device=self.device, dtype=self.torch_dtype)
            kv_source_latents = self._encode_input_image_latents_tensor(input_image=source_image, tiled=tiled)

        future_video_kv_metadata = None
        if self.action_reads_future_video_kv:
            temporal_factor = int(self.vae.temporal_downsample_factor)
            latent_t = (int(num_video_frames) - 1) // temporal_factor + 1
            latent_shape = (
                int(kv_source_latents.shape[0]),
                int(kv_source_latents.shape[1]),
                latent_t,
                int(kv_source_latents.shape[3]),
                int(kv_source_latents.shape[4]),
            )
            substrate_latents = self._build_future_video_substrate_latents(
                kv_source_latents,
                latent_shape,
                generator=generator,
                rand_device=rand_device,
            )
            future_context = self._prefill_future_video_kv(
                latents_video=substrate_latents,
                action_seq_len=int(latents_action.shape[1]) + dynamics_prefix_len,
                context=(
                    context.detach()
                    if getattr(self, "dynamics_placement", "video") == "action"
                    else context
                ),
                context_mask=context_mask,
                fuse_vae_embedding_in_latents=fuse_flag,
                probe=probe,
                dynamics_prefix_len=dynamics_prefix_len,
            )
            video_pre = future_context["video_pre"]
            video_seq_len = int(future_context["video_seq_len"])
            tokens_per_frame = int(future_context["tokens_per_frame"])
            attention_mask = future_context["attention_mask"]
            video_kv_cache = future_context["video_kv_cache"]
            register_layout = future_context["register_layout"]
            # Cached video includes typed registers; attention heatmaps should
            # consume only the original spatial C/F prefix.
            trace_video_seq_len = self._spatial_trace_video_seq_len(
                register_layout,
                video_seq_len,
            )
            future_video_kv_metadata = {
                "enabled": True,
                "path": "Fsub-deploy",
                "sigma": self.future_video_kv_sigma,
                "timestep": int(self.train_video_scheduler.num_train_timesteps),
                "num_video_frames": int(num_video_frames),
                "num_latent_frames": latent_t,
                "video_forward_count": 1,
                "video_scheduler_step_count": 0,
                "tokens_per_frame": tokens_per_frame,
                "register_layout": register_layout,
            }
        else:
            timestep_video = torch.zeros(
                (kv_source_latents.shape[0],),
                dtype=kv_source_latents.dtype,
                device=self.device,
            )
            video_pre = self.video_expert.pre_dit(
                x=kv_source_latents,
                timestep=timestep_video,
                context=context,
                context_mask=context_mask,
                action=None,
                fuse_vae_embedding_in_latents=fuse_flag,
            )
            video_pre = self._augment_video_pre_with_registers(video_pre)
            video_seq_len = int(video_pre["tokens"].shape[1])
            tokens_per_frame = int(video_pre["meta"]["tokens_per_frame"])
            register_layout = self._video_register_layout(video_pre)
            trace_video_seq_len = self._spatial_trace_video_seq_len(
                register_layout,
                video_seq_len,
            )
            attention_mask = self._build_mot_attention_mask(
                video_seq_len=video_seq_len,
                action_seq_len=latents_action.shape[1] + self._action_dynamics_prefix_len(),
                video_tokens_per_frame=tokens_per_frame,
                device=video_pre["tokens"].device,
                register_layout=register_layout,
                dynamics_prefix_len=self._action_dynamics_prefix_len(),
            )
            if probe is not None:
                if not hasattr(probe, "begin_video"):
                    raise TypeError("`probe` must implement begin_video(...).")
                probe.begin_video(
                    seq_len=video_seq_len,
                    tokens_per_frame=tokens_per_frame,
                    register_layout=register_layout,
                    path="current-only",
                    sigma=0.0,
                    grid_size=video_pre["meta"].get("grid_size"),
                    extra_metadata={"timestep": 0.0},
                )
            video_kv_cache = self.mot.prefill_video_cache(
                video_tokens=video_pre["tokens"],
                video_freqs=video_pre["freqs"],
                video_t_mod=video_pre["t_mod"],
                video_context_payload={
                    "context": video_pre["context"],
                    "mask": video_pre["context_mask"],
                },
                video_attention_mask=attention_mask[:video_seq_len, :video_seq_len],
                **({} if probe is None else {"probe": probe}),
            )

        if attention_tracer is not None and hasattr(attention_tracer, "set_video_metadata"):
            attention_tracer.set_video_metadata(
                grid_size=video_pre["meta"].get("grid_size"),
                video_seq_len=trace_video_seq_len,
                tokens_per_frame=video_pre["meta"].get("tokens_per_frame"),
            )
        # d260614 / kv_intervention_wan22_libero_h1_probe
        # Apply the dated first-frame cached-video-K/V intervention after video prefill.
        video_kv_cache, kv_intervention_meta = apply_kv_intervention_20260614(
            video_kv_cache,
            kv_intervention,
            first_frame_tokens=tokens_per_frame,
        )
        if dynamics_prefix_len > 0 and cache_override is not None:
            overrides = cache_override if isinstance(cache_override, (list, tuple)) else [cache_override]
            for override in overrides:
                slot_group = (
                    override.get("slot_group")
                    if isinstance(override, dict)
                    else getattr(override, "slot_group", None)
                )
                if str(slot_group).strip().upper() == "D":
                    raise ValueError(
                        "Video D-slot cache intervention is invalid for action-side dynamics; "
                        "the Video cache contains only C/F."
                    )
        video_kv_cache, cache_override_meta = apply_slot_cache_overrides(
            video_kv_cache,
            cache_override,
            tokens_per_frame=tokens_per_frame,
            register_layout=register_layout,
        )

        inference_schedule = None
        if sigma_nodes_override is not None:
            if student_anchor_indices is not None:
                raise ValueError("`sigma_nodes_override` and `student_anchor_indices` are mutually exclusive.")
            sigma_nodes = sigma_nodes_override.to(device=self.device, dtype=torch.float32)
            if sigma_nodes.ndim != 1 or sigma_nodes.numel() != num_inference_steps + 1:
                raise ValueError(
                    "`sigma_nodes_override` must contain num_inference_steps + 1 nodes, "
                    f"got shape {tuple(sigma_nodes.shape)} for steps={num_inference_steps}"
                )
            if not torch.all(sigma_nodes[:-1] > sigma_nodes[1:]):
                raise ValueError("`sigma_nodes_override` must be strictly decreasing.")
        elif student_anchor_indices is None:
            sigma_nodes = None
            inference_schedule = self.infer_action_scheduler.build_inference_schedule(
                num_inference_steps=num_inference_steps,
                device=self.device,
                dtype=latents_action.dtype,
                shift_override=sigma_shift,
            )
        else:
            reference_nodes = self.infer_action_scheduler.build_sigma_nodes(
                num_inference_steps=student_anchor_reference_steps,
                device=self.device,
                dtype=torch.float32,
                shift_override=sigma_shift,
            )
            anchor_tensor = torch.tensor(student_anchor_indices, device=self.device, dtype=torch.long)
            if len(student_anchor_indices) != num_inference_steps + 1:
                raise ValueError(
                    "`student_anchor_indices` must contain `num_inference_steps + 1` entries, "
                    f"got {len(student_anchor_indices)} for {num_inference_steps} steps"
                )
            sigma_nodes = reference_nodes.index_select(0, anchor_tensor)

        latents_action = self._rollout_action_with_cache(
            latents_action=latents_action,
            context=context,
            context_mask=context_mask,
            video_kv_cache=video_kv_cache,
            attention_mask=attention_mask,
            video_seq_len=video_seq_len,
            trace_video_seq_len=trace_video_seq_len,
            action_branch=action_branch,
            sigma_nodes=sigma_nodes,
            inference_schedule=inference_schedule,
            attention_tracer=attention_tracer,
        )

        result = {
            "action": latents_action[0].detach().to(device="cpu", dtype=torch.float32),
            "kv_intervention": kv_intervention_meta,
            "cache_override": cache_override_meta,
            "video_kv_cache_source": kv_source_label,
        }
        if probe is not None and hasattr(probe, "summary"):
            result["video_feature_probe"] = probe.summary()
        if future_video_kv_metadata is not None:
            result["future_video_kv"] = future_video_kv_metadata
        return result

    @torch.no_grad()
    def infer_action(
        self,
        prompt: Optional[str],
        input_image: torch.Tensor,
        action_horizon: int,
        proprio: Optional[torch.Tensor] = None,
        context: Optional[torch.Tensor] = None,
        context_mask: Optional[torch.Tensor] = None,
        negative_prompt: Optional[str] = None,
        text_cfg_scale: float = 1.0,
        num_inference_steps: int = 20,
        sigma_shift: Optional[float] = None,
        seed: Optional[int] = None,
        rand_device: str = "cpu",
        tiled: bool = False,
        kv_intervention: Optional[dict[str, Any]] = None,
        attention_tracer: Optional[Any] = None,
        video_kv_cache_source_image: Optional[torch.Tensor] = None,
        video_kv_cache_source_label: Optional[str] = None,
        num_video_frames: Optional[int] = None,
        student_anchor_indices: Optional[Sequence[int]] = None,
        student_anchor_reference_steps: int = 10,
        cache_override: CacheOverrideInput = None,
        probe: Optional[Any] = None,
    ) -> dict[str, Any]:
        return self._infer_action_with_branch(
            prompt=prompt,
            input_image=input_image,
            action_horizon=action_horizon,
            proprio=proprio,
            context=context,
            context_mask=context_mask,
            negative_prompt=negative_prompt,
            text_cfg_scale=text_cfg_scale,
            num_inference_steps=num_inference_steps,
            sigma_shift=sigma_shift,
            seed=seed,
            rand_device=rand_device,
            tiled=tiled,
            kv_intervention=kv_intervention,
            attention_tracer=attention_tracer,
            video_kv_cache_source_image=video_kv_cache_source_image,
            video_kv_cache_source_label=video_kv_cache_source_label,
            num_video_frames=num_video_frames,
            student_anchor_indices=student_anchor_indices,
            student_anchor_reference_steps=student_anchor_reference_steps,
            cache_override=cache_override,
            probe=probe,
            action_branch=None,
        )

    @torch.no_grad()
    def infer(
        self,
        prompt: Optional[str],
        input_image: torch.Tensor,
        num_frames: int,
        action: Optional[torch.Tensor] = None,
        action_horizon: Optional[int] = None,
        proprio: Optional[torch.Tensor] = None,
        context: Optional[torch.Tensor] = None,
        context_mask: Optional[torch.Tensor] = None,
        negative_prompt: Optional[str] = None,
        text_cfg_scale: float = 5.0,
        action_cfg_scale: float = 1.0,
        num_inference_steps: int = 20,
        sigma_shift: Optional[float] = None,
        seed: Optional[int] = None,
        rand_device: str = "cpu",
        tiled: bool = False,
    ):
        return self.infer_joint(
            prompt=prompt,
            input_image=input_image,
            num_video_frames=num_frames,
            action_horizon=action_horizon,
            action=action,
            proprio=proprio,
            context=context,
            context_mask=context_mask,
            negative_prompt=negative_prompt,
            text_cfg_scale=text_cfg_scale,
            num_inference_steps=num_inference_steps,
            sigma_shift=sigma_shift,
            seed=seed,
            rand_device=rand_device,
            tiled=tiled,
        )

    def save_checkpoint(self, path, optimizer=None, step=None):
        parent = os.path.dirname(path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        payload = {
            "mot": self.mot.state_dict(),
            "step": step,
            "torch_dtype": str(self.torch_dtype),
            "register_slot_order": getattr(self, "register_slot_order", "CRDF"),
            "dynamics_placement": self._normalize_dynamics_placement(
                getattr(self, "dynamics_placement", "video")
            ),
            "checkpoint_format_version": FASTWAM_CHECKPOINT_FORMAT_VERSION,
            "architecture_contract": self.architecture_contract(),
            "semantic_lam_moe_enabled": bool(getattr(self, "semantic_lam_moe_enabled", False)),
            "semantic_lam_moe_config": dict(
                getattr(self, "semantic_lam_moe_config", {"enabled": False})
            ),
            "trainable_signature": sorted(
                name for name, parameter in self.named_parameters() if parameter.requires_grad
            ),
        }
        if self.proprio_encoder is not None:
            payload["proprio_encoder"] = self.proprio_encoder.state_dict()
        if self.dynamics_geometry_head is not None:
            payload["dynamics_geometry_head"] = self.dynamics_geometry_head.state_dict()
        dynamics_lam_distill_head = getattr(self, "dynamics_lam_distill_head", None)
        if dynamics_lam_distill_head is not None:
            payload["dynamics_lam_distill_head"] = dynamics_lam_distill_head.state_dict()
        dynamics_lam_semantic_moe = getattr(self, "dynamics_lam_semantic_moe", None)
        if dynamics_lam_semantic_moe is not None:
            payload["dynamics_lam_semantic_moe"] = dynamics_lam_semantic_moe.state_dict()
        dynamics_dila_distill_head = getattr(self, "dynamics_dila_distill_head", None)
        if dynamics_dila_distill_head is not None:
            payload["dynamics_dila_distill_head"] = dynamics_dila_distill_head.state_dict()
        if self.readability_geo_proj is not None:
            payload["readability_geo_proj"] = self.readability_geo_proj.state_dict()
        if self.vggt_geo_proj is not None:
            payload["vggt_geo_proj"] = self.vggt_geo_proj.state_dict()
        if self.vggt_r_inject_proj is not None:
            payload["vggt_r_inject_proj"] = self.vggt_r_inject_proj.state_dict()
        if optimizer is not None:
            payload["optimizer"] = optimizer.state_dict()
        torch.save(payload, path)

    def save_action_branch_checkpoint(self, path, action_branch=None, step=None, **metadata):
        """Save only an action branch for EMA student deployment."""
        if self._normalize_dynamics_placement(
            getattr(self, "dynamics_placement", "video")
        ) == "action":
            raise ValueError(
                "Action branch checkpoints are unsupported for action-side dynamics placement."
            )
        parent = os.path.dirname(path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        branch = self.mot.mixtures["action"] if action_branch is None else action_branch
        payload = {
            "action_state": {
                key: value.detach().cpu()
                for key, value in branch.state_dict().items()
            },
            "step": step,
            "register_slot_order": getattr(self, "register_slot_order", "CRDF"),
            "dynamics_placement": "video",
            "checkpoint_format_version": FASTWAM_CHECKPOINT_FORMAT_VERSION,
            "architecture_contract": self.architecture_contract(),
            "metadata": metadata,
        }
        torch.save(payload, path)

    def load_action_branch_checkpoint(self, path):
        """Overlay an action-only checkpoint onto the canonical action branch."""
        if self._normalize_dynamics_placement(
            getattr(self, "dynamics_placement", "video")
        ) == "action":
            raise ValueError(
                "Action branch checkpoints are unsupported for action-side dynamics placement."
            )
        payload = torch.load(path, map_location="cpu")
        if "action_state" not in payload:
            raise ValueError(f"Action checkpoint missing `action_state`: {path}")
        self._validate_checkpoint_architecture(payload, path)
        self._validate_checkpoint_slot_order(payload, path)
        self.mot.mixtures["action"].load_state_dict(payload["action_state"], strict=True)
        return payload

    @classmethod
    def _checkpoint_slot_order(
        cls, payload: dict[str, Any], path: str
    ) -> Optional[str]:
        """Read layout metadata and reject contradictory duplicate labels."""
        top_level = payload.get("register_slot_order")
        nested_metadata = payload.get("metadata")
        nested = (
            nested_metadata.get("register_slot_order")
            if isinstance(nested_metadata, dict)
            else None
        )
        top_normalized = (
            cls._normalize_register_slot_order(top_level)
            if top_level is not None
            else None
        )
        nested_normalized = (
            cls._normalize_register_slot_order(nested)
            if nested is not None
            else None
        )
        if (
            top_normalized is not None
            and nested_normalized is not None
            and top_normalized != nested_normalized
        ):
            raise ValueError(
                "Checkpoint contains conflicting `register_slot_order` metadata: "
                f"top-level={top_normalized}, metadata={nested_normalized}, checkpoint={path}"
            )
        return top_normalized if top_normalized is not None else nested_normalized

    def _validate_checkpoint_slot_order(self, payload: dict[str, Any], path: str) -> None:
        """Reject checkpoints whose physical register semantics differ from this model."""
        expected = self._normalize_register_slot_order(
            getattr(self, "register_slot_order", "CRDF")
        )
        actual = self._checkpoint_slot_order(payload, path)
        if actual is None:
            if expected == "CRFD":
                raise ValueError(
                    "Checkpoint is missing `register_slot_order`; refusing to load it into CRFD. "
                    f"checkpoint={path}"
                )
            return
        if actual != expected:
            raise ValueError(
                "Checkpoint register slot order does not match the current model: "
                f"checkpoint={actual}, current={expected}, path={path}"
            )

    def load_checkpoint(
        self,
        path,
        optimizer=None,
        *,
        resume_optimizer=False,
        allow_missing_semantic_lam_moe=False,
    ):
        if resume_optimizer and optimizer is None:
            raise ValueError("`resume_optimizer=true` requires an optimizer instance.")
        payload = torch.load(path, map_location="cpu")
        checkpoint_version = self._validate_checkpoint_architecture(payload, path)
        self._validate_checkpoint_slot_order(payload, path)
        if "mot" in payload:
            self.mot.load_state_dict(
                payload["mot"],
                strict=checkpoint_version >= 3,
            )
        elif "dit" in payload:
            logger.warning("Loading legacy `dit` checkpoint into video expert only.")
            self.video_expert.load_state_dict(payload["dit"], strict=False)
        else:
            raise ValueError(f"Checkpoint missing both `mot` and `dit` keys: {path}")
        if self.proprio_encoder is not None:
            if "proprio_encoder" in payload:
                self.proprio_encoder.load_state_dict(payload["proprio_encoder"], strict=True)
            else:
                logger.warning("Checkpoint has no `proprio_encoder` weights; keeping current `proprio_encoder` params.")
        elif "proprio_encoder" in payload:
            logger.warning("Checkpoint contains `proprio_encoder` weights but current model has `proprio_dim=None`; ignoring.")

        if self.dynamics_geometry_head is not None:
            if "dynamics_geometry_head" in payload:
                self.dynamics_geometry_head.load_state_dict(payload["dynamics_geometry_head"], strict=True)
            else:
                logger.warning(
                    "Checkpoint has no `dynamics_geometry_head` weights; keeping current randomly initialized head."
                )
        elif "dynamics_geometry_head" in payload:
            logger.warning("Checkpoint contains `dynamics_geometry_head` weights but current model disables it; ignoring.")

        dynamics_lam_distill_head = getattr(self, "dynamics_lam_distill_head", None)
        if dynamics_lam_distill_head is not None:
            if "dynamics_lam_distill_head" in payload:
                dynamics_lam_distill_head.load_state_dict(payload["dynamics_lam_distill_head"], strict=True)
            else:
                logger.warning(
                    "Checkpoint has no `dynamics_lam_distill_head` weights; keeping current randomly initialized head."
                )
        elif "dynamics_lam_distill_head" in payload:
            logger.warning("Checkpoint contains `dynamics_lam_distill_head` weights but current model disables it; ignoring.")

        dynamics_lam_semantic_moe = getattr(self, "dynamics_lam_semantic_moe", None)
        if dynamics_lam_semantic_moe is not None:
            if "dynamics_lam_semantic_moe" in payload:
                payload_config = payload.get("semantic_lam_moe_config", None)
                if payload_config is not None:
                    normalized_payload_config = SemanticResidualLAMoE.normalize_config(payload_config)
                    if normalized_payload_config != self.semantic_lam_moe_config:
                        raise ValueError(
                            "Semantic LA MoE checkpoint config mismatch: "
                            f"checkpoint={normalized_payload_config} current={self.semantic_lam_moe_config}."
                        )
                else:
                    logger.warning(
                        "Checkpoint contains `dynamics_lam_semantic_moe` weights without "
                        "`semantic_lam_moe_config` metadata."
                    )
                dynamics_lam_semantic_moe.load_state_dict(
                    payload["dynamics_lam_semantic_moe"],
                    strict=True,
                )
            elif allow_missing_semantic_lam_moe:
                logger.warning(
                    "Checkpoint has no `dynamics_lam_semantic_moe` weights; keeping the "
                    "current randomly initialized module for weights initialization only."
                )
            else:
                raise ValueError(
                    "Checkpoint is missing `dynamics_lam_semantic_moe` weights. "
                    "Use allow_missing_semantic_lam_moe=true only for weights initialization."
                )
        elif "dynamics_lam_semantic_moe" in payload:
            logger.warning(
                "Checkpoint contains `dynamics_lam_semantic_moe` weights but current model disables it; ignoring."
            )

        dynamics_dila_distill_head = getattr(self, "dynamics_dila_distill_head", None)
        if dynamics_dila_distill_head is not None:
            if "dynamics_dila_distill_head" in payload:
                dynamics_dila_distill_head.load_state_dict(payload["dynamics_dila_distill_head"], strict=True)
            else:
                logger.warning(
                    "Checkpoint has no `dynamics_dila_distill_head` weights; keeping current randomly initialized head."
                )
        elif "dynamics_dila_distill_head" in payload:
            logger.warning("Checkpoint contains `dynamics_dila_distill_head` weights but current model disables it; ignoring.")

        for name in ("readability_geo_proj", "vggt_geo_proj", "vggt_r_inject_proj"):
            module = getattr(self, name, None)
            if module is not None:
                if name in payload:
                    module.load_state_dict(payload[name], strict=True)
                else:
                    logger.warning("Checkpoint has no `%s` weights; keeping current randomly initialized params.", name)
            elif name in payload:
                logger.warning("Checkpoint contains `%s` weights but current model disables it; ignoring.", name)

        if resume_optimizer:
            if "optimizer" not in payload:
                raise ValueError("Checkpoint has no optimizer state for exact optimizer resume.")
            optimizer.load_state_dict(payload["optimizer"])
        elif optimizer is not None and "optimizer" in payload:
            logger.warning("Optimizer state is present but was not loaded; this is weights initialization mode.")
        return payload

    def forward(self, *args, **kwargs):
        return self.training_loss(*args, **kwargs)
