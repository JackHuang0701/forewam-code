"""Trainer for action-only step distillation."""

from __future__ import annotations

import copy
import hashlib
import json
import logging
from pathlib import Path

import torch

from .action_distillation import (
    ActionMacroFutureKVRegDDistiller,
    ActionMacroTrajectoryDistiller,
    ActionOneStepMacroOneDPDistiller,
    ActionOneStepMacroTrajectoryDistiller,
    ActionStepDistiller,
)
from .trainer import Wan22Trainer

logger = logging.getLogger(__name__)


class ActionDistillTrainer(Wan22Trainer):
    """Reuse the project trainer while replacing only its loss/EMA path."""

    def __init__(self, model, *args, **kwargs):
        if str(getattr(model, "dynamics_placement", "video")).strip().lower() == "action":
            raise ValueError(
                "ActionDistillTrainer does not support action-side dynamics placement."
            )
        super().__init__(model, *args, **kwargs)

    def _before_optimizer_setup(self):
        if str(getattr(self.model, "dynamics_placement", "video")).strip().lower() == "action":
            raise ValueError(
                "ActionDistillTrainer does not support action-side dynamics placement."
            )
        teacher_steps = int(self.cfg.get("teacher_inference_steps", 10))
        student_steps = int(self.cfg.get("student_inference_steps", 2))
        self.distill_objective = str(self.cfg.get("distill_objective", "x0_consistency_v1"))
        if self.distill_objective not in (
            "x0_consistency_v1",
            "macro_velocity_v2",
            "macro_velocity_onedp_v3",
            "macro_velocity_1step_v2",
            "macro_velocity_onedp_v3_1step",
            "macro_velocity_onedp_v3_regd_future_kv",
        ):
            raise ValueError(f"Unknown action distillation objective: {self.distill_objective}")
        if teacher_steps != 10:
            raise ValueError("Action distillation requires teacher_inference_steps=10.")
        if self.distill_objective in (
            "macro_velocity_v2",
            "macro_velocity_onedp_v3",
            "macro_velocity_onedp_v3_regd_future_kv",
        ) and student_steps != 2:
            raise ValueError(f"{self.distill_objective} requires student_inference_steps=2.")
        if self.distill_objective in ("macro_velocity_1step_v2", "macro_velocity_onedp_v3_1step") and student_steps != 1:
            raise ValueError(f"{self.distill_objective} requires student_inference_steps=1.")
        if self.distill_objective == "x0_consistency_v1" and student_steps not in (1, 2):
            raise ValueError("x0_consistency_v1 requires student_inference_steps=1 or 2.")
        if int(self.cfg.eval_num_inference_steps) != student_steps:
            raise ValueError(
                "Action distillation evaluation steps must match student_inference_steps."
            )

        if self.distill_objective in (
            "macro_velocity_v2",
            "macro_velocity_onedp_v3",
            "macro_velocity_1step_v2",
            "macro_velocity_onedp_v3_1step",
            "macro_velocity_onedp_v3_regd_future_kv",
        ):
            future_kv_objective = self.distill_objective == "macro_velocity_onedp_v3_regd_future_kv"
            if future_kv_objective and not bool(getattr(self.model, "action_reads_future_video_kv", False)):
                raise ValueError(
                    "macro_velocity_onedp_v3_regd_future_kv requires action_reads_future_video_kv=true."
                )
            if future_kv_objective and str(getattr(self.model, "register_slot_order", "CRDF")) != "CRFD":
                raise ValueError(
                    "macro_velocity_onedp_v3_regd_future_kv requires register_slot_order=CRFD."
                )
            if not future_kv_objective and bool(getattr(self.model, "action_reads_future_video_kv", False)):
                raise ValueError("Action macro distillation only supports detached first-frame video K/V cache.")
            if future_kv_objective and not bool(getattr(self.model.mot, "typed_registers_enabled", False)):
                raise ValueError(
                    "macro_velocity_onedp_v3_regd_future_kv requires registers.enabled=true."
                )
            if not future_kv_objective and bool(getattr(self.model.mot, "typed_registers_enabled", False)):
                raise ValueError("Action macro distillation requires registers.enabled=false.")
            if future_kv_objective and int(getattr(self.model.mot, "num_dynamics_registers", 0)) != 16:
                raise ValueError(
                    "macro_velocity_onedp_v3_regd_future_kv requires 16 dynamics registers."
                )
            if future_kv_objective and float(getattr(self.model, "future_video_kv_sigma", 1.0)) != 1.0:
                raise ValueError(
                    "macro_velocity_onedp_v3_regd_future_kv requires future_video_kv_sigma=1.0."
                )
            expected_trainable = {
                "video_expert": False,
                "action_expert": True,
                "mot_registers": False,
                # ``None`` keeps the trainer's legacy umbrella behavior for
                # dynamics-register parameters; it does not make them trainable
                # when the dedicated dynamics heads are frozen.
                "dynamics_registers": None,
                "dynamics_geometry_head": False,
                "dynamics_lam_distill_head": False,
                "dynamics_lam_semantic_moe": False,
                "dynamics_dila_distill_head": False,
                "readability_geo_projs": False,
                "proprio_encoder": False,
            }
            if self.trainable_cfg != expected_trainable:
                raise ValueError(
                    "Action macro distillation requires only the canonical action branch to be trainable; "
                    f"got {self.trainable_cfg!r}."
                )
            if float(self.cfg.get("teacher_sigma_shift", 5.0)) != 5.0:
                raise ValueError("Action macro distillation requires teacher_sigma_shift=5.0.")
            if float(self.cfg.get("student_sigma_shift", 5.0)) != 5.0:
                raise ValueError("Action macro distillation requires student_sigma_shift=5.0.")
            if future_kv_objective and self.cfg.get("distill_cache_mode", "future_kv_detached") != "future_kv_detached":
                raise ValueError(
                    "macro_velocity_onedp_v3_regd_future_kv requires distill_cache_mode=future_kv_detached."
                )
            anchors = tuple(int(index) for index in self.cfg.get("student_anchor_indices", [0, 8, 10]))
            expected_anchors = (
                (0, 10)
                if self.distill_objective in ("macro_velocity_1step_v2", "macro_velocity_onedp_v3_1step")
                else (0, 8, 10)
            )
            if anchors != expected_anchors:
                raise ValueError(
                    f"{self.distill_objective} requires student_anchor_indices={list(expected_anchors)}."
                )

        self._load_base_checkpoint()

        online_action = self.model.mot.mixtures["action"]
        model_dtype = next(online_action.parameters()).dtype
        self.teacher_action = copy.deepcopy(online_action).to(
            device=self.accelerator.device,
            dtype=model_dtype,
        )
        self.target_action = copy.deepcopy(online_action).to(
            device=self.accelerator.device,
            dtype=model_dtype,
        )
        self.teacher_action.requires_grad_(False)
        self.target_action.requires_grad_(False)
        self.teacher_action.eval()
        self.target_action.eval()
        self._assert_independent_action_branches(
            online_action,
            self.teacher_action,
            self.target_action,
        )

        self.ema_decay = float(self.cfg.get("ema_decay", 0.995))
        if self.distill_objective in ("macro_velocity_v2", "macro_velocity_onedp_v3"):
            self.action_distiller = ActionMacroTrajectoryDistiller(
                self.teacher_action,
                self.target_action,
                teacher_inference_steps=teacher_steps,
                student_inference_steps=student_steps,
                teacher_sigma_shift=float(self.cfg.get("teacher_sigma_shift", 5.0)),
                macro_velocity_weight=float(self.cfg.get("macro_velocity_weight", 1.0)),
                distribution_matching_weight=float(self.cfg.get("distribution_matching_weight", 0.0)),
                closed_loop_weight=float(self.cfg.get("closed_loop_weight", 0.0)),
                native_weight=float(self.cfg.get("native_action_weight", 0.0)),
                student_anchor_indices=tuple(
                    int(index) for index in self.cfg.get("student_anchor_indices", [0, 8, 10])
                ),
                huber_c=float(self.cfg.get("huber_c", 1e-3)),
            )
        elif self.distill_objective == "macro_velocity_onedp_v3_regd_future_kv":
            self.action_distiller = ActionMacroFutureKVRegDDistiller(
                self.teacher_action,
                self.target_action,
                teacher_inference_steps=teacher_steps,
                student_inference_steps=student_steps,
                teacher_sigma_shift=float(self.cfg.get("teacher_sigma_shift", 5.0)),
                macro_velocity_weight=float(self.cfg.get("macro_velocity_weight", 1.0)),
                distribution_matching_weight=float(self.cfg.get("distribution_matching_weight", 0.1)),
                closed_loop_weight=float(self.cfg.get("closed_loop_weight", 0.5)),
                native_weight=float(self.cfg.get("native_action_weight", 0.01)),
                student_anchor_indices=tuple(
                    int(index) for index in self.cfg.get("student_anchor_indices", [0, 8, 10])
                ),
                huber_c=float(self.cfg.get("huber_c", 1e-3)),
            )
        elif self.distill_objective == "macro_velocity_1step_v2":
            self.action_distiller = ActionOneStepMacroTrajectoryDistiller(
                self.teacher_action,
                self.target_action,
                teacher_inference_steps=teacher_steps,
                student_inference_steps=student_steps,
                teacher_sigma_shift=float(self.cfg.get("teacher_sigma_shift", 5.0)),
                student_anchor_indices=tuple(
                    int(index) for index in self.cfg.get("student_anchor_indices", [0, 10])
                ),
                macro_velocity_weight=float(self.cfg.get("macro_velocity_weight", 1.0)),
                huber_c=float(self.cfg.get("huber_c", 1e-3)),
            )
        elif self.distill_objective == "macro_velocity_onedp_v3_1step":
            self.action_distiller = ActionOneStepMacroOneDPDistiller(
                self.teacher_action,
                self.target_action,
                teacher_inference_steps=teacher_steps,
                student_inference_steps=student_steps,
                teacher_sigma_shift=float(self.cfg.get("teacher_sigma_shift", 5.0)),
                student_anchor_indices=tuple(
                    int(index) for index in self.cfg.get("student_anchor_indices", [0, 10])
                ),
                macro_velocity_weight=float(self.cfg.get("macro_velocity_weight", 1.0)),
                distribution_matching_weight=float(self.cfg.get("distribution_matching_weight", 0.1)),
                native_weight=float(self.cfg.get("native_action_weight", 0.01)),
                huber_c=float(self.cfg.get("huber_c", 1e-3)),
            )
        else:
            self.action_distiller = ActionStepDistiller(
                self.teacher_action,
                self.target_action,
                teacher_inference_steps=teacher_steps,
                student_inference_steps=student_steps,
                consistency_weight=float(self.cfg.get("consistency_weight", 1.0)),
                native_weight=float(self.cfg.get("native_action_weight", 0.1)),
                huber_c=float(self.cfg.get("huber_c", 1e-3)),
            )

    def _load_base_checkpoint(self):
        checkpoint_value = self.cfg.get("base_checkpoint", None)
        if not checkpoint_value:
            raise ValueError(
                "ActionDistillTrainer requires `base_checkpoint` to initialize "
                "the online student, frozen teacher, and EMA target."
            )
        checkpoint_path = Path(str(checkpoint_value))
        if not checkpoint_path.is_file():
            raise FileNotFoundError(f"Action distillation base checkpoint not found: {checkpoint_path}")

        logger.info("Loading action distillation base policy before branch copies: %s", checkpoint_path)
        # CRDF and CRFD have identical parameter keys; verify semantic layout
        # metadata before loading any weights so an incompatible base cannot
        # partially mutate the model.
        expected_order = str(getattr(self.model, "register_slot_order", "CRDF"))
        validate_slot_order = getattr(self.model, "_validate_checkpoint_slot_order", None)
        if expected_order == "CRFD":
            raw_payload = torch.load(checkpoint_path, map_location="cpu")
            if callable(validate_slot_order):
                validate_slot_order(raw_payload, str(checkpoint_path))
            else:
                actual_order = raw_payload.get("register_slot_order")
                if actual_order is None and isinstance(raw_payload.get("metadata"), dict):
                    actual_order = raw_payload["metadata"].get("register_slot_order")
                if actual_order != "CRFD":
                    raise ValueError(
                        "CRFD action distillation requires base checkpoint metadata "
                        f"register_slot_order=CRFD, got {actual_order!r}: {checkpoint_path}"
                    )
        payload = self.model.load_checkpoint(str(checkpoint_path), optimizer=None)
        if "mot" not in payload:
            raise ValueError(
                "Action distillation base checkpoint must contain a complete `mot` state: "
                f"{checkpoint_path}"
            )
        expected_keys = set(self.model.mot.state_dict())
        checkpoint_keys = set(payload["mot"])
        if expected_keys != checkpoint_keys:
            missing = sorted(expected_keys - checkpoint_keys)
            unexpected = sorted(checkpoint_keys - expected_keys)
            raise ValueError(
                "Action distillation base checkpoint does not exactly match the configured MoT; "
                f"missing={missing[:10]}, unexpected={unexpected[:10]}"
            )
        self.base_checkpoint_identity = self._checkpoint_identity(checkpoint_path)

    def _checkpoint_identity(self, checkpoint_path: Path) -> dict:
        identity = None
        if getattr(self.accelerator, "is_main_process", True):
            digest = hashlib.sha256()
            with checkpoint_path.open("rb") as handle:
                for chunk in iter(lambda: handle.read(16 * 1024 * 1024), b""):
                    digest.update(chunk)
            identity = {
                "path": str(checkpoint_path.resolve()),
                "size_bytes": checkpoint_path.stat().st_size,
                "sha256": digest.hexdigest(),
            }
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            values = [identity]
            torch.distributed.broadcast_object_list(values, src=0)
            identity = values[0]
        if identity is None:
            raise RuntimeError("Failed to broadcast action distillation base checkpoint identity.")
        return identity

    @staticmethod
    def _assert_independent_action_branches(online_action, *branches):
        online_params = list(online_action.parameters())
        all_branches = [online_action, *branches]
        for branch in branches:
            branch_params = list(branch.parameters())
            if len(branch_params) != len(online_params):
                raise RuntimeError("Action branch parameter counts differ after deepcopy.")
            for online_param, branch_param in zip(online_params, branch_params):
                if online_param.data_ptr() == branch_param.data_ptr():
                    raise RuntimeError("Action teacher/target unexpectedly shares parameter storage with online branch.")
        for left_idx, left in enumerate(all_branches):
            for right in all_branches[left_idx + 1:]:
                for left_param, right_param in zip(left.parameters(), right.parameters()):
                    if left_param.data_ptr() == right_param.data_ptr():
                        raise RuntimeError("Action branches unexpectedly share parameter storage.")

    def _compute_training_loss(self, sample):
        loss, loss_dict = self.action_distiller(self.model, sample)
        return loss, loss_dict

    @torch.no_grad()
    def _after_optimizer_step(self):
        online_model = self.accelerator.unwrap_model(self.model)
        online_action = online_model.mot.mixtures["action"]
        for target_param, online_param in zip(
            self.target_action.parameters(),
            online_action.parameters(),
        ):
            target_param.lerp_(online_param.detach(), 1.0 - self.ema_decay)

    @torch.no_grad()
    def evaluate(self):
        """Evaluate the EMA action branch without changing public inference defaults."""
        if self.distill_objective in (
            "macro_velocity_v2",
            "macro_velocity_onedp_v3",
            "macro_velocity_1step_v2",
            "macro_velocity_onedp_v3_1step",
            "macro_velocity_onedp_v3_regd_future_kv",
        ):
            # V2 paired evaluation must reuse one cache/noise across Teacher and
            # EMA branches; the standalone trajectory evaluator owns that path.
            logger.info("Skipping legacy joint evaluation for macro_velocity_v2; use paired trajectory evaluator.")
            return None
        online_model = self.accelerator.unwrap_model(self.model)
        online_action = online_model.mot.mixtures["action"]
        online_state = {
            key: value.detach().clone()
            for key, value in online_action.state_dict().items()
        }
        try:
            online_action.load_state_dict(self.target_action.state_dict(), strict=True)
            return super().evaluate()
        finally:
            online_action.load_state_dict(online_state, strict=True)

    def save_checkpoint(self):
        checkpoint_info = super().save_checkpoint()
        state_path = checkpoint_info["state_path"]
        self.accelerator.wait_for_everyone()
        if self.accelerator.is_main_process:
            step_tag = f"step_{self.global_step:06d}"
            target_path = Path(self.weights_dir) / f"target_action_{step_tag}.pt"
            online_model = self.accelerator.unwrap_model(self.model)
            online_model.save_action_branch_checkpoint(
                target_path,
                action_branch=self.target_action,
                step=self.global_step,
                ema_decay=self.ema_decay,
                teacher_inference_steps=int(self.cfg.teacher_inference_steps),
                student_inference_steps=int(self.cfg.student_inference_steps),
                distill_objective=self.distill_objective,
                teacher_sigma_shift=float(self.cfg.get("teacher_sigma_shift", 5.0)),
                student_sigma_shift=float(self.cfg.get("student_sigma_shift", 5.0)),
                student_anchor_indices=list(
                    self.cfg.get("student_anchor_indices", [0, 5, 10])
                ),
                macro_velocity_weight=float(self.cfg.get("macro_velocity_weight", 1.0)),
                native_action_weight=float(self.cfg.get("native_action_weight", 0.0)),
                distribution_matching_weight=float(self.cfg.get("distribution_matching_weight", 0.0)),
                closed_loop_weight=float(self.cfg.get("closed_loop_weight", 0.0)),
                consistency_weight=float(self.cfg.get("consistency_weight", 0.0)),
                huber_c=float(self.cfg.get("huber_c", 1e-3)),
                base_checkpoint=str(self.cfg.base_checkpoint),
                base_checkpoint_identity=self.base_checkpoint_identity,
                action_reads_future_video_kv=bool(
                    getattr(online_model, "action_reads_future_video_kv", False)
                ),
                typed_registers_enabled=bool(getattr(online_model.mot, "typed_registers_enabled", False)),
                num_dynamics_registers=int(getattr(online_model.mot, "num_dynamics_registers", 0)),
                future_video_kv_sigma=float(getattr(online_model, "future_video_kv_sigma", 1.0)),
                register_slot_order=str(getattr(online_model, "register_slot_order", "CRDF")),
                distill_cache_mode=str(self.cfg.get("distill_cache_mode", "plain_first_frame_detached")),
            )
            state_file = Path(state_path) / "trainer_state.json"
            payload = {}
            if state_file.exists():
                with open(state_file, "r", encoding="utf-8") as handle:
                    payload = json.load(handle)
            payload["target_action_checkpoint"] = str(target_path)
            payload["distill_objective"] = self.distill_objective
            payload["teacher_inference_steps"] = int(self.cfg.teacher_inference_steps)
            payload["student_inference_steps"] = int(self.cfg.student_inference_steps)
            payload["teacher_sigma_shift"] = float(self.cfg.get("teacher_sigma_shift", 5.0))
            payload["student_sigma_shift"] = float(self.cfg.get("student_sigma_shift", 5.0))
            payload["student_anchor_indices"] = list(
                self.cfg.get("student_anchor_indices", [0, 5, 10])
            )
            payload["eval_num_inference_steps"] = int(self.cfg.eval_num_inference_steps)
            payload["ema_decay"] = self.ema_decay
            payload["macro_velocity_weight"] = float(self.cfg.get("macro_velocity_weight", 1.0))
            payload["native_action_weight"] = float(self.cfg.get("native_action_weight", 0.0))
            payload["distribution_matching_weight"] = float(self.cfg.get("distribution_matching_weight", 0.0))
            payload["closed_loop_weight"] = float(self.cfg.get("closed_loop_weight", 0.0))
            payload["consistency_weight"] = float(self.cfg.get("consistency_weight", 0.0))
            payload["huber_c"] = float(self.cfg.get("huber_c", 1e-3))
            payload["base_checkpoint_identity"] = self.base_checkpoint_identity
            payload["action_reads_future_video_kv"] = bool(
                getattr(online_model, "action_reads_future_video_kv", False)
            )
            payload["typed_registers_enabled"] = bool(
                getattr(online_model.mot, "typed_registers_enabled", False)
            )
            payload["num_dynamics_registers"] = int(
                getattr(online_model.mot, "num_dynamics_registers", 0)
            )
            payload["future_video_kv_sigma"] = float(
                getattr(online_model, "future_video_kv_sigma", 1.0)
            )
            payload["register_slot_order"] = str(
                getattr(online_model, "register_slot_order", "CRDF")
            )
            payload["distill_cache_mode"] = str(
                self.cfg.get("distill_cache_mode", "plain_first_frame_detached")
            )
            with open(state_file, "w", encoding="utf-8") as handle:
                json.dump(payload, handle, ensure_ascii=True, indent=2)
            checkpoint_info["target_action_path"] = str(target_path)
            # OneDP V3 one-step checkpoints are deployment artifacts at every
            # save interval; older objectives retain their historical
            # final-only overlay behavior.
            export_ema_overlay = self.distill_objective == "macro_velocity_onedp_v3_1step"
            if self.distill_objective in (
                "macro_velocity_v2",
                "macro_velocity_onedp_v3",
                "macro_velocity_1step_v2",
                "macro_velocity_onedp_v3_1step",
                "macro_velocity_onedp_v3_regd_future_kv",
            ) and (export_ema_overlay or self.global_step >= self.max_steps):
                if checkpoint_info.get("weights_path") is None:
                    raise RuntimeError("EMA overlay export requires a main-process online weights checkpoint.")
                online_payload = torch.load(checkpoint_info["weights_path"], map_location="cpu")
                target_payload = torch.load(target_path, map_location="cpu")
                validate_slot_order = getattr(online_model, "_validate_checkpoint_slot_order", None)
                validate_architecture = getattr(
                    online_model, "_validate_checkpoint_architecture", None
                )
                if callable(validate_architecture) and hasattr(
                    getattr(online_model, "mot", None), "video_num_layers"
                ):
                    validate_architecture(target_payload, str(target_path))
                    validate_architecture(
                        online_payload, str(checkpoint_info["weights_path"])
                    )
                if callable(validate_slot_order):
                    validate_slot_order(target_payload, str(target_path))
                    validate_slot_order(online_payload, str(checkpoint_info["weights_path"]))
                else:
                    expected_order = str(
                        getattr(online_model, "register_slot_order", "CRDF")
                    ).strip().upper()
                    actual_order = target_payload.get("register_slot_order")
                    if actual_order is None and isinstance(target_payload.get("metadata"), dict):
                        actual_order = target_payload["metadata"].get("register_slot_order")
                    if actual_order is None and expected_order == "CRFD":
                        raise ValueError(
                            "Checkpoint is missing `register_slot_order`; refusing to create "
                            f"a CRFD EMA overlay: checkpoint={target_path}"
                        )
                    if actual_order is not None and str(actual_order).strip().upper() != expected_order:
                        raise ValueError(
                            "EMA target checkpoint register slot order does not match the online model: "
                            f"checkpoint={actual_order!r}, current={expected_order!r}, path={target_path}"
                        )
                mot_state = online_payload.get("mot")
                target_state = target_payload.get("action_state")
                if mot_state is None or target_state is None:
                    raise ValueError("Cannot create EMA overlay: checkpoint payload is incomplete.")
                for key, value in target_state.items():
                    full_key = f"mixtures.action.{key}"
                    if full_key not in mot_state:
                        raise ValueError(f"Cannot create EMA overlay; missing MoT key: {full_key}")
                    mot_state[full_key] = value
                ema_path = Path(self.weights_dir) / f"step_{self.global_step:06d}_ema_target.pt"
                torch.save(online_payload, ema_path)
                checkpoint_info["ema_overlay_path"] = str(ema_path)
            logger.info(
                "[action-distill-ckpt] step=%d target_action=%s ema_overlay=%s",
                self.global_step,
                target_path,
                checkpoint_info.get("ema_overlay_path", "<final-only-or-disabled>"),
            )
        self.accelerator.wait_for_everyone()
        return checkpoint_info

    def _resume_or_load_checkpoint(self):
        if not self.resume:
            super()._resume_or_load_checkpoint()
            return
        resume_path = Path(str(self.resume))
        if not resume_path.is_dir():
            raise ValueError(
                "ActionDistillTrainer resume requires a full state directory with target-action metadata."
            )
        state_file = resume_path / "trainer_state.json"
        target_path = None
        state_payload = {}
        if state_file.exists():
            with open(state_file, "r", encoding="utf-8") as handle:
                state_payload = json.load(handle)
            checkpoint_value = state_payload.get("target_action_checkpoint")
            if checkpoint_value:
                target_path = Path(checkpoint_value)
        if self.distill_objective in (
            "macro_velocity_v2",
            "macro_velocity_onedp_v3",
            "macro_velocity_1step_v2",
            "macro_velocity_onedp_v3_1step",
            "macro_velocity_onedp_v3_regd_future_kv",
        ):
            if state_payload.get("distill_objective") != self.distill_objective:
                raise ValueError(
                    f"Action distillation resume requires distill_objective={self.distill_objective} metadata."
                )
            expected = {
                "teacher_inference_steps": 10,
                "student_inference_steps": 2 if self.distill_objective in (
                    "macro_velocity_v2",
                    "macro_velocity_onedp_v3",
                    "macro_velocity_onedp_v3_regd_future_kv",
                ) else 1,
                "teacher_sigma_shift": 5.0,
                "student_sigma_shift": 5.0,
                "student_anchor_indices": [0, 8, 10] if self.distill_objective in (
                    "macro_velocity_v2",
                    "macro_velocity_onedp_v3",
                    "macro_velocity_onedp_v3_regd_future_kv",
                ) else [0, 10],
            }
            if self.distill_objective in (
                "macro_velocity_onedp_v3",
                "macro_velocity_onedp_v3_1step",
                "macro_velocity_onedp_v3_regd_future_kv",
            ):
                expected.update(
                    macro_velocity_weight=float(self.cfg.get("macro_velocity_weight", 1.0)),
                    distribution_matching_weight=float(self.cfg.get("distribution_matching_weight", 0.1)),
                    closed_loop_weight=float(
                        self.cfg.get(
                            "closed_loop_weight",
                            0.5
                            if self.distill_objective in (
                                "macro_velocity_onedp_v3",
                                "macro_velocity_onedp_v3_regd_future_kv",
                            )
                            else 0.0,
                        )
                    ),
                    native_action_weight=float(self.cfg.get("native_action_weight", 0.01)),
                    consistency_weight=float(self.cfg.get("consistency_weight", 0.0)),
                    huber_c=float(self.cfg.get("huber_c", 1e-3)),
                )
            if self.distill_objective == "macro_velocity_onedp_v3_1step":
                expected.update(
                    eval_num_inference_steps=int(self.cfg.eval_num_inference_steps),
                    ema_decay=float(self.cfg.get("ema_decay", 0.995)),
                )
            if self.distill_objective == "macro_velocity_onedp_v3_regd_future_kv":
                expected.update(
                    action_reads_future_video_kv=True,
                    typed_registers_enabled=True,
                    num_dynamics_registers=16,
                    future_video_kv_sigma=1.0,
                    register_slot_order="CRFD",
                    distill_cache_mode="future_kv_detached",
                    eval_num_inference_steps=int(self.cfg.eval_num_inference_steps),
                    ema_decay=float(self.cfg.get("ema_decay", 0.995)),
                )
            for key, value in expected.items():
                if state_payload.get(key) != value:
                    raise ValueError(
                        "Action distillation resume metadata mismatch for "
                        f"{key}: {state_payload.get(key)!r} != {value!r}"
                    )
            if state_payload.get("base_checkpoint_identity") != self.base_checkpoint_identity:
                raise ValueError("Action distillation resume base checkpoint identity does not match the current configuration.")
        elif state_payload.get("distill_objective") not in (None, "x0_consistency_v1"):
            raise ValueError("V1 resume cannot load a non-V1 distillation state.")
        if target_path is None:
            target_path = resume_path / "target_action.pt"
        if not target_path.exists():
            raise FileNotFoundError(f"Missing EMA target action checkpoint: {target_path}")
        target_payload = torch.load(target_path, map_location="cpu")
        if "action_state" not in target_payload:
            raise ValueError(f"Invalid action distillation checkpoint: {target_path}")
        model = getattr(self, "model", None)
        if model is not None:
            model = self.accelerator.unwrap_model(model)
        if model is not None and hasattr(model, "_validate_checkpoint_slot_order"):
            if hasattr(model, "_validate_checkpoint_architecture") and hasattr(
                getattr(model, "mot", None), "video_num_layers"
            ):
                model._validate_checkpoint_architecture(target_payload, str(target_path))
            model._validate_checkpoint_slot_order(target_payload, str(target_path))
        super()._resume_or_load_checkpoint()
        self.target_action.load_state_dict(target_payload["action_state"], strict=True)
