import logging
import hashlib
import json
import inspect
import os
import re
import shutil
from math import ceil
from pathlib import Path
import time

import numpy as np
import torch
from accelerate import Accelerator
from omegaconf import DictConfig, OmegaConf
from PIL import Image
from torch.optim.lr_scheduler import ConstantLR, CosineAnnealingLR, LinearLR, SequentialLR
from torch.utils.data import DataLoader

from .utils.fs import ensure_dir
from .utils.logging_config import get_logger, setup_logging
from .utils.pytorch_utils import set_global_seed
from .utils.samplers import ResumableEpochSampler
from .utils.video_io import save_mp4
from .utils.video_metrics import pil_frames_to_video_tensor, video_psnr, video_ssim

logger = get_logger(__name__)


class Wan22Trainer:
    def __init__(self, model, train_dataset, val_dataset=None, *, cfg: DictConfig):
        self.model = model
        self.train_dataset = train_dataset
        self.val_dataset = val_dataset
        self.cfg = cfg
        self.output_dir = str(cfg.output_dir)
        self.learning_rate = float(cfg.learning_rate)
        self.weight_decay = float(cfg.weight_decay)
        self.batch_size = int(cfg.batch_size)
        self.num_workers = int(cfg.num_workers)
        self.num_epochs = int(cfg.num_epochs)
        max_steps = cfg.max_steps
        self.max_steps = int(max_steps) if max_steps is not None else None
        self.log_every = int(cfg.log_every)
        self.save_every = int(cfg.save_every)
        self.eval_every = int(cfg.eval_every)
        self.eval_num_inference_steps = int(cfg.eval_num_inference_steps)
        self.keep_last_state_only = bool(cfg.get("keep_last_state_only", True))
        self.gradient_accumulation_steps = int(cfg.gradient_accumulation_steps)
        self.max_grad_norm = float(cfg.max_grad_norm)
        self.seed = int(cfg.seed)
        
        self.resume = cfg.resume
        self.mixed_precision = str(cfg.mixed_precision).strip().lower()
        if self.mixed_precision not in {"no", "fp16", "bf16"}:
            raise ValueError(
                f"Unsupported mixed_precision: {cfg.mixed_precision}. "
                "Expected one of: ['no', 'fp16', 'bf16']."
            )
        self.wandb_enabled = bool(cfg.wandb.enabled)

        self.accelerator = Accelerator(
            gradient_accumulation_steps=self.gradient_accumulation_steps,
            mixed_precision=self.mixed_precision,
            step_scheduler_with_optimizer=False,
        )
        deepspeed_plugin = self.accelerator.state.deepspeed_plugin
        if deepspeed_plugin is not None:
            # DeepSpeed clips inside backward/engine.step; the later Accelerate
            # clip_grad_norm_ call does not configure its clipping threshold.
            deepspeed_plugin.deepspeed_config["gradient_clipping"] = self.max_grad_norm
        
        logger.info(
            "Accelerate training: distributed_type=%s zero_stage=%s world_size=%d process_index=%d cfg_mixed_precision=%s accelerator_mixed_precision=%s grad_accum=%d grad_clip=%.4f",
            self.accelerator.distributed_type,
            self.accelerator.state.deepspeed_plugin.deepspeed_config.get("zero_optimization", {}).get("stage", "unknown"),
            self.accelerator.num_processes,
            self.accelerator.process_index,
            self.mixed_precision,
            self.accelerator.mixed_precision,
            self.gradient_accumulation_steps,
            self.max_grad_norm,
        )
        logger.info("using accelerator.device=%s", self.accelerator.device)
        worker_init_fn = set_global_seed(self.seed, get_worker_init_fn=True)
        self._assert_dataset_length_consistent(self.train_dataset, "train_dataset")
        if self.val_dataset is not None:
            self._assert_dataset_length_consistent(self.val_dataset, "val_dataset")

        # Freeze non-trainable modules before optimizer/deepspeed initialization.
        # This keeps the requested modules trainable when ZeRO builds optimizer state.
        self.trainable_cfg = self._resolve_trainable_cfg(cfg)
        self._apply_trainable_mode(self.model, self.trainable_cfg)
        self._before_optimizer_setup()
        trainable_params = [p for p in self.model.parameters() if p.requires_grad]
        if not trainable_params:
            raise ValueError("No trainable parameters selected by `trainable` config.")
        self.optimizer = torch.optim.AdamW(
            trainable_params,
            lr=self.learning_rate,
            weight_decay=self.weight_decay,
            betas=(0.9, 0.95),
        )
        
        self.train_loader = self._build_loader(self.train_dataset, worker_init_fn=worker_init_fn)
        self.first_epoch_sample_order_hash = self.train_sampler.first_epoch_order_hash()
        logger.info(
            "Matched-run first-epoch sample-order hash: %s",
            self.first_epoch_sample_order_hash,
        )
        total_train_steps = self._estimate_total_train_steps()
        self.max_steps = total_train_steps
        warmup_steps = int(total_train_steps * 0.05)
        self.scheduler = self._build_scheduler(
            scheduler_type=cfg.lr_scheduler_type,
            total_train_steps=total_train_steps,
            warmup_steps=warmup_steps,
        )
        self.global_step = 0
        self.epoch = 0
        self.batch_in_epoch = 0

        self.checkpoint_root = os.path.join(self.output_dir, "checkpoints")
        self.weights_dir = os.path.join(self.checkpoint_root, "weights")
        self.state_dir = os.path.join(self.checkpoint_root, "state")
        self.eval_dir = os.path.join(self.output_dir, "eval")

        ensure_dir(self.output_dir)
        ensure_dir(self.checkpoint_root)
        ensure_dir(self.weights_dir)
        ensure_dir(self.state_dir)
        ensure_dir(self.eval_dir)

        self.model, self.optimizer, self.train_loader, self.scheduler = self.accelerator.prepare(
            self.model, self.optimizer, self.train_loader, self.scheduler
        )
        unwrapped_model = self.accelerator.unwrap_model(self.model)
        lam_teacher = getattr(unwrapped_model, "lam_teacher", None)
        if lam_teacher is not None:
            parse_teacher_dtype = getattr(unwrapped_model, "_parse_lam_teacher_dtype", None)
            if callable(parse_teacher_dtype):
                lam_distill_cfg = getattr(unwrapped_model, "lam_distill_cfg", {})
                teacher_dtype = parse_teacher_dtype(
                    lam_distill_cfg.get("teacher_dtype", getattr(unwrapped_model, "torch_dtype", torch.float32))
                )
                lam_teacher.to(device=getattr(unwrapped_model, "device", None), dtype=teacher_dtype)
                logger.info(
                    "Restored frozen LAM teacher dtype after distributed prepare: %s",
                    teacher_dtype,
                )
        self.optimizer.zero_grad(set_to_none=True)
        self.wandb_run = None
        self._init_wandb()
        self._resume_or_load_checkpoint()

        if os.environ.get("FASTWAM_AUDIT_BF16_RESUME") == "1":
            from .utils.resume_audit import audit_bf16_resume
            if not self.resume or not Path(str(self.resume)).is_dir():
                raise ValueError("BF16 resume audit requires a full state directory")
            audit_bf16_resume(self.model, self.scheduler, str(self.resume),
                              self.accelerator.process_index, self.max_grad_norm)

        val_size = len(self.val_dataset) if self.val_dataset is not None else len(self.train_dataset)
        logger.info("Train/val dataset size: %d/%d", len(self.train_dataset), val_size)

    def _before_optimizer_setup(self):
        """Load initial weights before Adam/ZeRO copy parameters into master weights."""
        if self.resume and not Path(str(self.resume)).is_dir():
            self._resume_or_load_checkpoint()

    def _compute_training_loss(self, sample):
        train_model = self.model if hasattr(self.model, "training_loss") else self.accelerator.unwrap_model(self.model)
        return train_model.training_loss(sample)

    def _after_optimizer_step(self):
        """Hook invoked after a successful optimizer/scheduler update."""

    def _check_finite_training_value(self, value, name):
        local_value = torch.as_tensor(value, device=self.accelerator.device).detach().float().reshape(1)
        values = self.accelerator.gather(local_value)
        bad_ranks = (~torch.isfinite(values)).nonzero(as_tuple=True)[0].cpu().tolist()
        if bad_ranks:
            # Every rank reaches the same decision before further collectives.
            raise FloatingPointError(
                f"Non-finite {name}: step={self.global_step + 1} epoch={self.epoch} "
                f"batch_in_epoch={self.batch_in_epoch} ranks={bad_ranks} "
                f"values={values.cpu().tolist()}; aborting without saving a checkpoint."
            )

    def _init_wandb(self):
        if not self.wandb_enabled or not self.accelerator.is_main_process:
            return
        try:
            import wandb
        except ImportError as e:
            raise ImportError(
                "wandb logging is enabled in config (`wandb.enabled=true`) but wandb is not installed."
            ) from e

        self.wandb_run = wandb.init(
            entity=self.cfg.wandb.workspace,
            project=self.cfg.wandb.project,
            name=self.cfg.wandb.name,
            group=None if self.cfg.wandb.group in (None, "null", "") else str(self.cfg.wandb.group),
            mode=self.cfg.wandb.mode,
            dir=self.output_dir,
        )
        logger.info(
            "Initialized wandb run: workspace=%s project=%s name=%s",
            self.cfg.wandb.workspace,
            self.cfg.wandb.project,
            self.cfg.wandb.name,
        )

    def _wandb_log(self, payload: dict):
        if self.wandb_run is None:
            return
        self.wandb_run.log(payload, step=self.global_step)

    def _finish_wandb(self):
        if self.wandb_run is None:
            return
        self.wandb_run.finish()
        self.wandb_run = None

    def _build_loader(self, dataset, worker_init_fn=None):
        self.train_sampler = ResumableEpochSampler(
            dataset=dataset,
            seed=self.seed,
            batch_size=self.batch_size,
            num_processes=self.accelerator.num_processes,
        )
        self.data_loader_generator = torch.Generator(device="cpu").manual_seed(self.seed)
        return DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=False,
            sampler=self.train_sampler,
            num_workers=self.num_workers,
            pin_memory=torch.cuda.is_available(),
            worker_init_fn=worker_init_fn,
            generator=self.data_loader_generator,
        )

    def _assert_dataset_length_consistent(self, dataset, dataset_name: str):
        if not hasattr(dataset, "__len__"):
            raise TypeError(f"`{dataset_name}` must implement __len__ for rank consistency checks.")

        local_length = len(dataset)
        gathered_lengths = self.accelerator.gather(
            torch.tensor([local_length], device=self.accelerator.device, dtype=torch.int64)
        ).reshape(-1)
        if torch.all(gathered_lengths == gathered_lengths[0]):
            return

        if self.accelerator.is_main_process:
            print(f"[dataset-check] {dataset_name} length mismatch across ranks after initialization:")
            for rank, rank_length in enumerate(gathered_lengths.cpu().tolist()):
                print(f"rank {rank}: {rank_length}")
        self.accelerator.wait_for_everyone()
        raise RuntimeError(
            f"{dataset_name} length mismatch across ranks: {gathered_lengths.cpu().tolist()}"
        )

    def _estimate_total_train_steps(self) -> int:
        if self.max_steps is not None:
            return max(int(self.max_steps), 1)

        if not hasattr(self.train_dataset, "__len__"):
            raise TypeError("`train_dataset` must implement __len__ when `max_steps` is None.")

        num_processes = max(int(self.accelerator.num_processes), 1)
        global_batch_size = max(self.batch_size * num_processes, 1)
        micro_steps_per_epoch = max(ceil(len(self.train_dataset) / global_batch_size), 1)
        opt_steps_per_epoch = max(
            ceil(micro_steps_per_epoch / self.gradient_accumulation_steps),
            1,
        )
        return max(opt_steps_per_epoch * self.num_epochs, 1)

    def _build_scheduler(self, scheduler_type, total_train_steps: int, warmup_steps: int = 0):
        scheduler_type = str(scheduler_type).strip().lower()
        total_train_steps = max(int(total_train_steps), 1)
        warmup_steps = min(max(int(warmup_steps), 0), total_train_steps - 1)

        remaining_steps = max(total_train_steps - warmup_steps, 1)
        if scheduler_type == "cosine":
            main_scheduler = CosineAnnealingLR(
                self.optimizer,
                T_max=remaining_steps,
                eta_min=self.learning_rate * 0.01,
            )
        elif scheduler_type == "constant":
            main_scheduler = ConstantLR(self.optimizer, factor=1.0, total_iters=remaining_steps)
        else:
            raise ValueError(
                f"Unsupported lr_scheduler_type: {scheduler_type}. "
                "Expected one of: ['cosine', 'constant']."
            )

        if warmup_steps <= 0:
            return main_scheduler

        warmup_scheduler = LinearLR(
            self.optimizer,
            start_factor=1.0 / warmup_steps,
            end_factor=1.0,
            total_iters=warmup_steps,
        )
        return SequentialLR(
            self.optimizer,
            schedulers=[warmup_scheduler, main_scheduler],
            milestones=[warmup_steps],
        )
    
    def _estimate_eta(self):
        elapsed = max(time.perf_counter() - self.run_start_time, 1e-6)
        done_steps = max(self.global_step - self.run_start_step, 1)
        steps_per_sec = done_steps / elapsed
        remaining_steps = max(self.max_steps - self.global_step, 0)
        eta_seconds = int(remaining_steps / max(steps_per_sec, 1e-9))
        eta_h, eta_rem = divmod(eta_seconds, 3600)
        eta_m, eta_s = divmod(eta_rem, 60)
        return f"{eta_h:02d}:{eta_m:02d}:{eta_s:02d}", steps_per_sec

    def _resume_or_load_checkpoint(self):
        resume = self.resume
        if not resume:
            return
        resume_path = Path(str(resume))
        if resume_path.is_dir():
            logger.info("Resuming full training state from directory: %s", resume)
            self.load_training_state(str(resume_path))
            return
        if not resume_path.exists():
            raise FileNotFoundError(f"Resume checkpoint not found: {resume}")
        if getattr(self, "_initial_weights_loaded", False):
            return
        logger.info("Loading weight checkpoint as initialization only: %s", resume)
        self.accelerator.unwrap_model(self.model).load_checkpoint(
            str(resume_path),
            optimizer=None,
            resume_optimizer=False,
            allow_missing_semantic_lam_moe=True,
        )
        self._initial_weights_loaded = True
        logger.warning(
            "Loaded .pt weights only; optimizer/scheduler/step were reset. "
            "Use a state directory for exact resume."
        )

    def _set_dit_only_train_mode(self):
        # Restore the configured train/eval modes after evaluation.
        logger.info("Restoring configured trainable modules: %s", self.trainable_cfg)
        model = self.accelerator.unwrap_model(self.model)
        self._apply_trainable_mode(model, self.trainable_cfg)

    @staticmethod
    def _normalize_trainable_cfg(trainable_cfg):
        defaults = {
            "video_expert": True,
            "action_expert": True,
            "mot_registers": True,
            # None preserves the legacy umbrella behavior; a bool overrides
            # only dynamics-register parameters.
            "dynamics_registers": None,
            "dynamics_geometry_head": True,
            "dynamics_lam_distill_head": False,
            "dynamics_lam_semantic_moe": False,
            "dynamics_dila_distill_head": False,
            "readability_geo_projs": True,
            "proprio_encoder": True,
        }
        if trainable_cfg is None:
            return defaults
        normalized = dict(defaults)
        for key in normalized:
            if key in trainable_cfg:
                value = trainable_cfg[key]
                normalized[key] = (
                    None if value is None and key == "dynamics_registers" else bool(value)
                )
        unknown = sorted(set(trainable_cfg.keys()) - set(defaults))
        if unknown:
            raise ValueError(f"Unknown `trainable` keys: {unknown}. Allowed keys: {sorted(defaults)}")
        return normalized

    @classmethod
    def _resolve_trainable_cfg(cls, cfg: DictConfig):
        trainable_cfg = cfg.get("trainable", None)
        if trainable_cfg is None and cfg.get("model", None) is not None:
            model_cfg = cfg.get("model")
            if hasattr(model_cfg, "get"):
                trainable_cfg = model_cfg.get("trainable", None)
        return cls._normalize_trainable_cfg(trainable_cfg)

    @staticmethod
    def _set_module_trainable(module, enabled: bool):
        if module is None:
            return
        module.train(bool(enabled))
        module.requires_grad_(bool(enabled))

    @classmethod
    def _apply_trainable_mode(cls, model, trainable_cfg):
        model.eval()
        model.requires_grad_(False)
        dit = getattr(model, "dit", None)
        if dit is None:
            raise ValueError("Model does not expose `dit`; cannot apply trainable config.")
        dit.train()
        mixtures = getattr(dit, "mixtures", {})
        video_expert = mixtures["video"] if "video" in mixtures else None
        action_expert = mixtures["action"] if "action" in mixtures else None
        cls._set_module_trainable(video_expert, bool(trainable_cfg["video_expert"]))
        cls._set_module_trainable(action_expert, bool(trainable_cfg["action_expert"]))
        dynamics_registers_enabled = (
            bool(trainable_cfg["dynamics_registers"])
            if trainable_cfg["dynamics_registers"] is not None
            else bool(trainable_cfg["mot_registers"])
        )
        for name in (
            "readability_registers",
            "dynamics_registers",
            "dynamics_temporal_group_embeddings",
            "dynamics_within_group_embeddings",
        ):
            param = getattr(dit, name, None)
            if param is not None:
                enabled = (
                    bool(trainable_cfg["mot_registers"])
                    if name == "readability_registers"
                    else dynamics_registers_enabled
                )
                param.requires_grad_(enabled)
        cls._set_module_trainable(
            getattr(model, "dynamics_geometry_head", None),
            bool(trainable_cfg["dynamics_geometry_head"]),
        )
        action_latent_supervision_disabled = (
            str(getattr(model, "dynamics_placement", "video")).strip().lower() == "action"
            and float(getattr(model, "loss_lambda_dynamics_lam_distill", 0.0)) == 0.0
            and float(getattr(model, "loss_lambda_dynamics_cdlam_distill", 0.0)) == 0.0
        )
        cls._set_module_trainable(
            getattr(model, "dynamics_lam_distill_head", None),
            bool(trainable_cfg["dynamics_lam_distill_head"]) and not action_latent_supervision_disabled,
        )
        cls._set_module_trainable(
            getattr(model, "dynamics_lam_semantic_moe", None),
            bool(trainable_cfg["dynamics_lam_semantic_moe"]) and not action_latent_supervision_disabled,
        )
        cls._set_module_trainable(
            getattr(model, "dynamics_dila_distill_head", None),
            bool(trainable_cfg["dynamics_dila_distill_head"]),
        )
        cls._set_module_trainable(getattr(model, "lam_teacher", None), False)
        cls._set_module_trainable(getattr(model, "dila_teacher", None), False)
        cls._set_module_trainable(getattr(model, "cdlam_teacher", None), False)
        if (
            (
                float(getattr(model, "loss_lambda_dynamics_lam_distill", 0.0)) > 0.0
                or float(getattr(model, "loss_lambda_dynamics_cdlam_distill", 0.0)) > 0.0
            )
            and getattr(model, "dynamics_lam_distill_head", None) is not None
            and not bool(trainable_cfg["dynamics_lam_distill_head"])
        ):
            logger.warning(
                "A 32-D dynamics distillation loss is enabled but "
                "`trainable.dynamics_lam_distill_head=false`; the distill head will stay frozen."
            )
        if (
            float(getattr(model, "loss_lambda_dynamics_dila_distill", 0.0)) > 0.0
            and getattr(model, "dynamics_dila_distill_head", None) is not None
            and not bool(trainable_cfg["dynamics_dila_distill_head"])
        ):
            logger.warning(
                "`loss.lambda_dynamics_dila_distill > 0` but "
                "`trainable.dynamics_dila_distill_head=false`; the distill head will stay frozen."
            )
        for name in ("readability_geo_proj", "vggt_r_inject_proj"):
            cls._set_module_trainable(
                getattr(model, name, None),
                bool(trainable_cfg["readability_geo_projs"]),
            )
        cls._set_module_trainable(getattr(model, "vggt_geo_proj", None), False)
        cls._set_module_trainable(getattr(model, "vggt_aggregator", None), False)
        proprio_encoder = getattr(model, "proprio_encoder", None)
        cls._set_module_trainable(proprio_encoder, bool(trainable_cfg["proprio_encoder"]))
        semantic_moe = getattr(model, "dynamics_lam_semantic_moe", None)
        if semantic_moe is not None and (
            not bool(trainable_cfg["dynamics_lam_semantic_moe"])
            or action_lam_disabled
        ):
            logger.warning(
                "Semantic LA MoE is enabled but `trainable.dynamics_lam_semantic_moe=false`; "
                "the module will remain frozen."
            )
        semantic_params = 0 if semantic_moe is None else sum(
            parameter.numel() for parameter in semantic_moe.parameters()
        )
        action_total_params = 0 if action_expert is None else sum(
            parameter.numel() for parameter in action_expert.parameters()
        )
        action_trainable_params = 0 if action_expert is None else sum(
            parameter.numel() for parameter in action_expert.parameters() if parameter.requires_grad
        )
        total_trainable_params = sum(
            parameter.numel() for parameter in model.parameters() if parameter.requires_grad
        )
        logger.info(
            "Trainable summary: semantic_lam_moe_enabled=%s dynamics_lam_semantic_moe_trainable=%s "
            "dynamics_registers_trainable=%s dynamics_lam_distill_head_trainable=%s "
            "semantic_moe_parameter_count=%d action_parameter_count=%d "
            "action_trainable_parameter_count=%d total_trainable_parameter_count=%d",
            bool(getattr(model, "semantic_lam_moe_enabled", False)),
            bool(trainable_cfg["dynamics_lam_semantic_moe"]),
            dynamics_registers_enabled,
            bool(trainable_cfg["dynamics_lam_distill_head"]),
            semantic_params,
            action_total_params,
            action_trainable_params,
            total_trainable_params,
        )
        log_trainable_status = getattr(model, "log_trainable_status", None)
        if callable(log_trainable_status):
            log_trainable_status()

    @staticmethod
    def _apply_dit_only_train_mode(model):
        Wan22Trainer._apply_trainable_mode(
            model,
            {
                "video_expert": True,
                "action_expert": True,
                "mot_registers": True,
                "dynamics_registers": None,
                "dynamics_geometry_head": True,
                "dynamics_lam_distill_head": False,
                "dynamics_lam_semantic_moe": False,
                "dynamics_dila_distill_head": False,
                "readability_geo_projs": True,
                "proprio_encoder": True,
            },
        )

    @staticmethod
    def _to_batched_eval_sample(sample):
        video = sample["video"]
        prompt = sample["prompt"]
        action = sample.get("action", None)
        proprio = sample.get("proprio", None)
        context = sample.get("context", None)
        context_mask = sample.get("context_mask", None)
        semantic_context_mask = sample.get("semantic_context_mask", None)

        if not isinstance(video, torch.Tensor):
            raise TypeError(
                f"Expected tensor video for evaluation, got {type(video)}. "
                "Evaluation now expects `video` with shape [3,T,H,W] or [B,3,T,H,W]."
            )
        if video.ndim == 4:
            video = video.unsqueeze(0)
        if video.ndim != 5:
            raise ValueError(f"Expected video shape [3,T,H,W] or [B,3,T,H,W], got {tuple(video.shape)}")
        num_video_frames = video.shape[2]
        if num_video_frames <= 1:
            raise ValueError(f"`sample['video']` must have at least 2 frames for action evaluation, got {num_video_frames}")

        if isinstance(prompt, str):
            prompt = [prompt]
        elif isinstance(prompt, tuple):
            prompt = list(prompt)
        elif not isinstance(prompt, list):
            raise TypeError(f"Expected prompt type str/list[str], got {type(prompt)}")
        if len(prompt) != video.shape[0]:
            raise ValueError(f"Prompt batch mismatch: len(prompt)={len(prompt)} vs video batch={video.shape[0]}")
        
        action_horizon = None
        action = None
        if "action" in sample:
            action = sample["action"]
            if not isinstance(action, torch.Tensor):
                raise TypeError(
                    f"`sample['action']` must be a torch.Tensor, got {type(action)}"
                )
            if action.ndim == 2:
                action = action.unsqueeze(0)
            if action.ndim != 3:
                raise ValueError(f"`sample['action']` must be 3D [B, T, a_dim], got shape {tuple(action.shape)}")
            if action.shape[1] % (num_video_frames - 1) != 0:
                raise ValueError(f"`sample['action']` temporal dimension must be divisible by video frames-1={num_video_frames - 1}, got {action.shape[1]}")
            action_horizon = int(action.shape[1])

        proprio = None
        if "proprio" in sample:
            proprio = sample["proprio"]
            if not isinstance(proprio, torch.Tensor):
                raise TypeError(f"`sample['proprio']` must be a torch.Tensor, got {type(proprio)}")
            if proprio.ndim == 2:
                proprio = proprio.unsqueeze(0)
            if proprio.ndim != 3:
                raise ValueError(f"`sample['proprio']` must be 3D [B, T, d], got shape {tuple(proprio.shape)}")

        if context is not None or context_mask is not None:
            if context is None or context_mask is None:
                raise ValueError("`context` and `context_mask` must both exist in eval sample.")
            if semantic_context_mask is not None and not isinstance(semantic_context_mask, torch.Tensor):
                raise TypeError(
                    "`sample['semantic_context_mask']` must be a torch.Tensor when provided."
                )
            if context.ndim == 2:
                context = context.unsqueeze(0)
            if context_mask.ndim == 1:
                context_mask = context_mask.unsqueeze(0)
            if semantic_context_mask is not None and semantic_context_mask.ndim == 1:
                semantic_context_mask = semantic_context_mask.unsqueeze(0)
            if context.ndim != 3 or context_mask.ndim != 2:
                raise ValueError(
                    f"`context/context_mask` must be [B,L,D]/[B,L], got {tuple(context.shape)} and {tuple(context_mask.shape)}"
                )
            if semantic_context_mask is not None:
                if semantic_context_mask.ndim != 2:
                    raise ValueError(
                        "`sample['semantic_context_mask']` must be 2D [B,L], "
                        f"got {tuple(semantic_context_mask.shape)}"
                    )
                if semantic_context_mask.shape != context_mask.shape:
                    raise ValueError(
                        "`sample['semantic_context_mask']` must match `context_mask`, "
                        f"got {tuple(semantic_context_mask.shape)} and {tuple(context_mask.shape)}"
                    )

        return {
            "video": video,
            "prompt": prompt,
            "action": action,
            "proprio": proprio,
            "context": context,
            "context_mask": context_mask,
            "semantic_context_mask": semantic_context_mask,
            "action_horizon": action_horizon,
        }

    @torch.no_grad()
    def evaluate(self):
        if self.val_dataset is None:
            return None

        model = self.accelerator.unwrap_model(self.model)
        was_dit_training = model.dit.training
        model.eval()

        # eval_index = (self.global_step + self.accelerator.process_index) % len(self.val_dataset)
        rng = torch.Generator(device="cpu").manual_seed(self.global_step + self.accelerator.process_index)
        eval_index = torch.randint(0, len(self.val_dataset), (1,), generator=rng).item()
        sample = self._to_batched_eval_sample(self.val_dataset[eval_index])

        # 1. training loss
        with self.accelerator.autocast():
            val_loss, _ = model.training_loss(sample)
            val_loss = val_loss.float().item()
        if bool(getattr(model, "action_only_training", False)):
            local_metrics = torch.tensor(
                [float(val_loss)],
                device=self.accelerator.device,
                dtype=torch.float32,
            ).unsqueeze(0)
            gathered_metrics = self.accelerator.gather_for_metrics(local_metrics)
            if was_dit_training:
                self._set_dit_only_train_mode()
            return {
                "val_loss": float(gathered_metrics[:, 0].mean().item()),
                "action_only": True,
            }
        
        prompt = sample["prompt"][0]
        video0 = sample["video"][0] # Tensor [3, T, H, W] in (-1, 1)
        action = sample["action"][0] if "action" in sample and sample["action"] is not None else None
        proprio = sample["proprio"][0, 0] if "proprio" in sample and sample["proprio"] is not None else None # from [1, T, d] to [d]
        input_image = video0[:, 0].unsqueeze(0)
        _, num_frames, _, _ = video0.shape

        # 2. inference and video saving
        infer_kwargs = {
            "input_image": input_image,
            "num_frames": num_frames,
            "action": action,
            "action_horizon": sample['action_horizon'],
            "proprio": proprio,
            "text_cfg_scale": 1.0,
            "action_cfg_scale": 1.0,
            "num_inference_steps": self.eval_num_inference_steps,
            "seed": 42,
            "tiled": False,
        }
        if sample["context"] is not None:
            infer_kwargs["prompt"] = None
            infer_kwargs["context"] = sample["context"][0]
            infer_kwargs["context_mask"] = sample["context_mask"][0]
        else:
            infer_kwargs["prompt"] = prompt

        pred = model.infer(
            **infer_kwargs,
        )
        
        pred_video = pred["video"]
        pred_action = pred.get("action", None)

        # 3. inference metrics against GT video
        pred_video_tensor = pil_frames_to_video_tensor(pred_video)
        gt_video_tensor = ((video0.detach().float().cpu().clamp(-1.0, 1.0) + 1.0) * 0.5).contiguous()

        assert pred_video_tensor.shape == gt_video_tensor.shape, (
            "Eval infer prediction/GT shape mismatch: "
            f"pred={tuple(pred_video_tensor.shape)} vs gt={tuple(gt_video_tensor.shape)}"
        )

        psnr_rollout_vs_gt = video_psnr(pred=pred_video_tensor, target=gt_video_tensor)
        ssim_rollout_vs_gt = video_ssim(pred=pred_video_tensor, target=gt_video_tensor)

        action_l1 = None
        action_l2 = None
        if action is not None and pred_action is not None:
            if sample["proprio"] is None:
                raise ValueError("Eval sample must contain `proprio` for action denormalization.")
            proprio = sample["proprio"].detach().to(device="cpu", dtype=torch.float32)
            
            processor = self.val_dataset.lerobot_dataset.processor

            denorm_actions = {}
            action_meta = processor.shape_meta["action"]
            state_meta = processor.shape_meta["state"]
            for action_name, raw_action in (("pred", pred_action), ("gt", action)):
                if not isinstance(raw_action, torch.Tensor):
                    raise TypeError(f"{action_name} action must be a torch.Tensor, got {type(raw_action)}")
                if raw_action.ndim == 2:
                    action_btd = raw_action.unsqueeze(0)
                elif raw_action.ndim == 3 and raw_action.shape[0] == 1:
                    action_btd = raw_action
                else:
                    raise ValueError(
                        f"{action_name} action must have shape [T, D] or [1, T, D], got {tuple(raw_action.shape)}"
                    )
                action_btd = action_btd.detach().to(device="cpu", dtype=torch.float32)

                batch = {
                    "action": action_btd,
                    "state": proprio,
                }
                batch = processor.action_state_merger.backward(batch)
                batch = processor.normalizer.backward(batch)
                merged_batch = {
                    "action": {meta["key"]: batch["action"][meta["key"]].squeeze(0) for meta in action_meta},
                    "state": {meta["key"]: batch["state"][meta["key"]].squeeze(0) for meta in state_meta},
                }
                merged_batch = processor.action_state_merger.forward(merged_batch)
                denorm_action = merged_batch["action"].unsqueeze(0)
                if denorm_action.ndim != 3 or denorm_action.shape[0] != 1:
                    raise ValueError(
                        f"Denormalized {action_name} action must have shape [1, T, D], got {tuple(denorm_action.shape)}"
                    )
                denorm_actions[action_name] = denorm_action

            pred_action_denorm = denorm_actions["pred"]
            gt_action_denorm = denorm_actions["gt"]

            if pred_action_denorm.shape != gt_action_denorm.shape:
                raise ValueError(
                    "Predicted action/GT action shape mismatch after denormalization: "
                    f"pred={tuple(pred_action_denorm.shape)} vs gt={tuple(gt_action_denorm.shape)}"
                )
            action_diff = pred_action_denorm - gt_action_denorm
            action_l1 = action_diff.abs().mean().item()
            action_l2 = action_diff.pow(2).mean().item()

        # 4. VAE reconstruction metrics against GT video
        gt_video_batch = video0.unsqueeze(0).to(device=model.device, dtype=model.torch_dtype)
        vae_latents = model._encode_video_latents(gt_video_batch, tiled=False)
        vae_recon_video = model._decode_latents(vae_latents, tiled=False)
        vae_video_tensor = pil_frames_to_video_tensor(vae_recon_video)

        assert vae_video_tensor.shape == gt_video_tensor.shape, (
            "Eval VAE reconstruction/GT shape mismatch: "
            f"vae={tuple(vae_video_tensor.shape)} vs gt={tuple(gt_video_tensor.shape)}"
        )

        psnr_decode_vs_gt = video_psnr(pred=vae_video_tensor, target=gt_video_tensor)
        ssim_decode_vs_gt = video_ssim(pred=vae_video_tensor, target=gt_video_tensor)

        psnr_rollout_vs_decode = video_psnr(pred=pred_video_tensor, target=vae_video_tensor)
        ssim_rollout_vs_decode = video_ssim(pred=pred_video_tensor, target=vae_video_tensor)

        stitched_video_tensor = torch.cat(
            [pred_video_tensor, vae_video_tensor, gt_video_tensor],
            dim=2,
        ).contiguous()
        stitched_frames = []
        for t in range(stitched_video_tensor.shape[1]):
            frame = (stitched_video_tensor[:, t].permute(1, 2, 0).clamp(0.0, 1.0).numpy() * 255.0).astype(np.uint8)
            stitched_frames.append(Image.fromarray(frame))

        video_path = os.path.join(
            self.eval_dir,
            f"step_{self.global_step:06d}_rank_{self.accelerator.process_index:03d}.mp4",
        )
        save_mp4(stitched_frames, video_path, fps=8)

        local_metrics = torch.tensor(
            [
                float(val_loss),
                float(psnr_rollout_vs_gt),
                float(ssim_rollout_vs_gt),
                float(psnr_rollout_vs_decode),
                float(ssim_rollout_vs_decode),
                float(psnr_decode_vs_gt),
                float(ssim_decode_vs_gt),
                float(action_l2) if action_l2 is not None else -1.0,
                float(action_l1) if action_l1 is not None else -1.0,
            ],
            device=self.accelerator.device,
            dtype=torch.float32,
        ).unsqueeze(0)
        gathered_metrics = self.accelerator.gather_for_metrics(local_metrics)
        mean_metrics = gathered_metrics[:, :7].mean(dim=0)
        action_l2_mean = gathered_metrics[:, 7].mean().item() if action_l2 is not None else None
        action_l1_mean = gathered_metrics[:, 8].mean().item() if action_l1 is not None else None

        if was_dit_training:
            self._set_dit_only_train_mode()

        result = {
            "val_loss": float(mean_metrics[0].item()),
            "psnr_rg": float(mean_metrics[1].item()),
            "ssim_rg": float(mean_metrics[2].item()),
            "psnr_rd": float(mean_metrics[3].item()),
            "ssim_rd": float(mean_metrics[4].item()),
            "psnr_dg": float(mean_metrics[5].item()),
            "ssim_dg": float(mean_metrics[6].item()),
            "video_path": video_path,
        }
        if action_l2_mean is not None:
            result["action_l2"] = float(action_l2_mean)
        if action_l1_mean is not None:
            result["action_l1"] = float(action_l1_mean)
        return result

    def _save_weights_checkpoint(self, step_tag: str):
        model = self.accelerator.unwrap_model(self.model)
        ckpt_path = os.path.join(self.weights_dir, f"{step_tag}.pt")
        # The shared filesystem can lose or delay directory visibility between ranks.
        ensure_dir(os.path.dirname(ckpt_path))
        model.save_checkpoint(ckpt_path, optimizer=None, step=self.global_step)
        return ckpt_path

    @staticmethod
    def _stable_payload_hash(payload) -> str:
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
        return hashlib.sha256(encoded.encode("utf-8")).hexdigest()

    def _resume_contract_metadata(self):
        model = self.accelerator.unwrap_model(self.model)
        semantic_config = dict(getattr(model, "semantic_lam_moe_config", {"enabled": False}))
        architecture_contract_fn = getattr(model, "architecture_contract", None)
        architecture_contract = (
            architecture_contract_fn() if callable(architecture_contract_fn) else None
        )
        optimization_contract_fn = getattr(model, "optimization_contract", None)
        optimization_contract = (
            optimization_contract_fn() if callable(optimization_contract_fn) else None
        )
        trainable_signature = sorted(
            name for name, parameter in model.named_parameters() if parameter.requires_grad
        )
        return {
            "checkpoint_format_version": int(getattr(model, "checkpoint_format_version", 1)),
            "register_slot_order": str(getattr(model, "register_slot_order", "CRDF")),
            "architecture_contract": architecture_contract,
            "architecture_contract_hash": self._stable_payload_hash(architecture_contract),
            "optimization_contract": optimization_contract,
            "optimization_contract_hash": self._stable_payload_hash(optimization_contract),
            "first_epoch_sample_order_hash": getattr(
                self, "first_epoch_sample_order_hash", None
            ),
            "semantic_lam_moe_enabled": bool(getattr(model, "semantic_lam_moe_enabled", False)),
            "semantic_lam_moe_config": semantic_config,
            "semantic_lam_moe_config_hash": self._stable_payload_hash(semantic_config),
            "trainable_signature_hash": self._stable_payload_hash(trainable_signature),
        }

    def _save_trainer_state(self, state_path: str):
        ensure_dir(state_path)
        state_file = os.path.join(state_path, "trainer_state.json")
        payload = {
            "global_step": int(self.global_step),
            "epoch": int(self.epoch),
            "batch_in_epoch": int(self.batch_in_epoch),
        }
        payload.update(self._resume_contract_metadata())
        with open(state_file, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=True, indent=2)

    def _prune_old_state_checkpoints(self, keep_state_path: str):
        keep_path = Path(keep_state_path).resolve()
        state_root = Path(self.state_dir)
        if not state_root.is_dir():
            return
        removed = []
        for candidate in sorted(state_root.iterdir()):
            if candidate.name == keep_path.name:
                continue
            if not candidate.is_dir() or not candidate.name.startswith("step_"):
                continue
            shutil.rmtree(candidate)
            removed.append(str(candidate))
        if removed:
            logger.info(
                "Removed old DeepSpeed state checkpoints, kept %s: %s",
                keep_state_path,
                removed,
            )

    def save_checkpoint(self):
        step_tag = f"step_{self.global_step:06d}"

        self.accelerator.wait_for_everyone()
        ckpt_path = None
        if self.accelerator.is_main_process:
            ckpt_path = self._save_weights_checkpoint(step_tag=step_tag)
        self.accelerator.wait_for_everyone()

        state_path = os.path.join(self.state_dir, step_tag)
        ensure_dir(state_path)
        self.accelerator.save_state(output_dir=state_path)
        if self.accelerator.is_main_process:
            self._save_trainer_state(state_path)
        self.accelerator.wait_for_everyone()
        if self.keep_last_state_only and self.accelerator.is_main_process:
            self._prune_old_state_checkpoints(keep_state_path=state_path)
        self.accelerator.wait_for_everyone()

        return {"weights_path": ckpt_path, "state_path": state_path}

    def load_training_state(self, state_dir: str):
        state_file = Path(state_dir) / "trainer_state.json"
        if not state_file.exists():
            raise ValueError(
                "Exact resume requires `trainer_state.json` with model/checkpoint metadata; "
                f"missing at {state_file}."
            )
        with open(state_file, "r", encoding="utf-8") as f:
            payload = json.load(f)
        expected = self._resume_contract_metadata()
        payload_version = int(payload.get("checkpoint_format_version", 1))
        expected_version = int(expected["checkpoint_format_version"])
        if payload_version > expected_version:
            raise ValueError(
                "Unsupported future trainer-state format: "
                f"checkpoint={payload_version}, current={expected_version}."
            )
        if expected_version == 4 and payload_version == 3:
            raw_contract = payload.get("architecture_contract")
            raw_contract_hash = payload.get("architecture_contract_hash")
            if raw_contract is None or raw_contract_hash is None:
                raise ValueError(
                    "v3 trainer state requires its raw architecture contract and hash."
                )
            if self._stable_payload_hash(raw_contract) != raw_contract_hash:
                raise ValueError("v3 trainer-state architecture contract hash is invalid.")
            model = self.accelerator.unwrap_model(self.model)
            normalize_contract = getattr(model, "_normalize_architecture_contract", None)
            if not callable(normalize_contract):
                raise ValueError("Current model cannot canonicalize a v3 architecture contract.")
            normalized_contract = normalize_contract(raw_contract, checkpoint_version=3)
            if normalized_contract.get("dynamics_placement") != "video":
                raise ValueError("v3 trainer state must canonicalize to video dynamics placement.")
            if normalized_contract != expected.get("architecture_contract"):
                raise ValueError(
                    "Exact resume metadata mismatch for architecture_contract: "
                    f"checkpoint={normalized_contract!r} "
                    f"current={expected.get('architecture_contract')!r}."
                )
            payload["checkpoint_format_version"] = expected_version
            payload["architecture_contract"] = normalized_contract
            payload["architecture_contract_hash"] = self._stable_payload_hash(
                normalized_contract
            )
            payload["optimization_contract"] = None
            payload["optimization_contract_hash"] = self._stable_payload_hash(None)
            payload_version = expected_version
        legacy_resume = (
            payload_version < 3
            and "architecture_contract" not in payload
            and expected.get("architecture_contract") is not None
        )
        if legacy_resume:
            contract = expected.get("architecture_contract")
            if contract is not None:
                if contract.get("dynamics_placement", "video") != "video":
                    raise ValueError(
                        "Legacy trainer state cannot resume action-side dynamics placement."
                    )
                legacy_identity30 = (
                    int(contract["video_num_layers"]) == int(contract["action_num_layers"]) == 30
                    and list(contract["action_video_layer_indices"]) == list(range(30))
                )
                if not legacy_identity30:
                    raise ValueError(
                        "Legacy trainer state without the v3 architecture contract is only "
                        "allowed for 30/30 identity models."
                    )
        required_metadata = [
            "semantic_lam_moe_enabled",
            "semantic_lam_moe_config_hash",
            "trainable_signature_hash",
        ]
        if not legacy_resume:
            required_metadata.extend(
                [
                    "checkpoint_format_version",
                    "architecture_contract",
                    "architecture_contract_hash",
                    "optimization_contract",
                    "optimization_contract_hash",
                    "first_epoch_sample_order_hash",
                ]
            )
        if expected["register_slot_order"] == "CRFD":
            required_metadata.append("register_slot_order")
        missing_metadata = [key for key in required_metadata if key not in payload]
        if missing_metadata:
            raise ValueError(
                "Exact resume metadata is incomplete; refusing to load optimizer/state: "
                f"missing={missing_metadata}."
            )
        validated_metadata = list(required_metadata)
        if "register_slot_order" in payload and "register_slot_order" not in validated_metadata:
            validated_metadata.append("register_slot_order")
        for key in validated_metadata:
            if payload[key] != expected[key]:
                raise ValueError(
                    "Exact resume metadata mismatch for "
                    f"{key}: checkpoint={payload[key]!r} current={expected[key]!r}."
                )

        self._load_accelerator_state(state_dir)
        if state_file.exists():
            self.global_step = int(payload["global_step"])

            if "epoch" in payload and "batch_in_epoch" in payload:
                self.epoch = int(payload["epoch"])
                self.batch_in_epoch = int(payload["batch_in_epoch"])
                self.train_sampler.set_epoch_offset(self.epoch)
                self.train_sampler.set_resume_batch_offset(self.batch_in_epoch)
                logger.info(
                    "Restored dataloader progress: epoch=%d batch_in_epoch=%d sample_offset=%d",
                    self.epoch,
                    self.batch_in_epoch,
                    self.batch_in_epoch * self.batch_size * self.accelerator.num_processes,
                )
            else:
                self.epoch = 0
                self.batch_in_epoch = 0
                self.train_sampler.clear_resume_batch_offset()
                logger.warning(
                    "State file does not contain `epoch`/`batch_in_epoch`; "
                    "optimizer/scheduler were restored, but dataloader progress resume is skipped."
                )
            self.accelerator.wait_for_everyone()
            return

    def _load_accelerator_state(self, state_dir):
        if not self.cfg.get("resume_lawam_offline_to_online", False):
            self.accelerator.load_state(input_dir=state_dir)
            return

        source_cfg = OmegaConf.load(Path(state_dir).parents[2] / "config.yaml")
        if source_cfg.model.lam_distill.teacher_mode != "offline_cache":
            raise ValueError("LaWAM transition requires an offline-cache source run.")
        model = self.accelerator.unwrap_model(self.model)
        teacher = getattr(model, "lam_teacher", None)
        if (getattr(model, "lawam_teacher_mode", None) != "online"
                or teacher is None or any(p.requires_grad for p in teacher.parameters())):
            raise ValueError("LaWAM transition requires a frozen online teacher.")
        # The offline checkpoint has no teacher keys. Keep strict student/state
        # loading while retaining the independently loaded, frozen online teacher.
        teacher = model._modules.pop("lam_teacher")
        try:
            self.accelerator.load_state(input_dir=state_dir)
        finally:
            model.add_module("lam_teacher", teacher)
        logger.info("Restored offline training state; retained frozen online LaWAM teacher.")

    def train(self):
        self._set_dit_only_train_mode()

        unwrapped_model = self.accelerator.unwrap_model(self.model)

        if self.max_steps is None:
            raise ValueError("`max_steps` must be set before entering the while-step training loop.")

        logger.info("Starting training with max_steps=%d.", self.max_steps)
        data_iter = iter(self.train_loader)
        self.run_start_step = self.global_step
        self.run_start_time = time.perf_counter()

        while self.global_step < self.max_steps:
            try:
                sample = next(data_iter)
                self.batch_in_epoch += 1
            except StopIteration:
                self.epoch += 1
                self.batch_in_epoch = 0
                self.train_sampler.clear_resume_batch_offset()
                data_iter = iter(self.train_loader)
                continue

            with self.accelerator.accumulate(self.model):
                with self.accelerator.autocast():
                    loss, loss_dict = self._compute_training_loss(sample)
                self._check_finite_training_value(loss, "loss before backward")
                self.accelerator.backward(loss)

                if self.accelerator.sync_gradients:
                    grad_norm = self.accelerator.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
                    if grad_norm is None:
                        grad_norm = self.model.get_global_grad_norm()
                    # DeepSpeed may already have stepped inside backward. Abort
                    # before checkpointing even when the loss itself was finite.
                    self._check_finite_training_value(grad_norm, "gradient norm after backward")
                    self.optimizer.step()
                    if not self.accelerator.optimizer_step_was_skipped:
                        self.scheduler.step()
                        self._after_optimizer_step()
                    self.optimizer.zero_grad(set_to_none=True)
                    self.global_step += 1
                    global_loss = float(
                        self.accelerator.gather(loss.detach().float().reshape(1)).mean().item()
                    )
                    global_loss_metrics = {}
                    for key, value in loss_dict.items():
                        metric_tensor = torch.tensor(float(value), device=loss.device, dtype=torch.float32).reshape(1)
                        global_loss_metrics[key] = float(
                            self.accelerator.gather(metric_tensor).mean().item()
                        )
                    grad_norm_tensor = torch.tensor(grad_norm, device=loss.device, dtype=torch.float32)
                    global_grad_norm = float(self.accelerator.gather(grad_norm_tensor).mean().item())

                    current_lr = float(self.optimizer.param_groups[0]["lr"])

                    if self.log_every > 0 and self.global_step % self.log_every == 0 and self.accelerator.is_main_process:
                        eta_str, steps_per_sec = self._estimate_eta()
                        description = "[train] epoch=%d step=%d/%d loss=%.4f " % (
                            self.epoch,
                            self.global_step,
                            self.max_steps,
                            global_loss,
                        )
                        if global_loss_metrics:
                            detail_str = " ".join([f"{k}={v:.4f}" for k, v in sorted(global_loss_metrics.items())])
                            description += detail_str + " "
                        description += "lr=%.2e speed=%.2f step/s, %.2f samples/s eta=%s" % (
                            current_lr,
                            steps_per_sec,
                            steps_per_sec * self.batch_size * self.accelerator.num_processes,
                            eta_str,
                        )
                        logger.info(description)

                        wandb_payload = {
                            "train/loss": global_loss,
                            "train/grad_norm": global_grad_norm,
                            "train/lr": current_lr,
                            "performance/steps_per_sec": steps_per_sec,
                            "performance/samples_per_sec": steps_per_sec * self.batch_size * self.accelerator.num_processes,
                        }
                        for key, value in global_loss_metrics.items():
                            wandb_payload[f"train/{key}"] = value
                        self._wandb_log(wandb_payload)

                    if (
                        self.eval_every > 0
                        and self.val_dataset is not None
                        and self.global_step % self.eval_every == 0
                    ):
                        metrics = self.evaluate()
                        self.accelerator.wait_for_everyone()
                        if metrics is not None and self.accelerator.is_main_process:
                            if metrics.get("action_only", False):
                                description = "[eval] step=%d val_loss=%.4f action_only=true" % (
                                    self.global_step,
                                    metrics["val_loss"],
                                )
                                logger.info(description)
                                eval_payload = {
                                    "eval/val_loss": float(metrics["val_loss"]),
                                }
                            else:
                                description = "[eval] step=%d val_loss=%.4f infer_psnr=%.4f infer_ssim=%.4f" % (
                                    self.global_step,
                                    metrics["val_loss"],
                                    metrics["psnr_rd"],
                                    metrics["ssim_rd"],
                                )
                                if "action_l2" in metrics:
                                    description += " action_l2=%.4f" % metrics["action_l2"]
                                if "action_l1" in metrics:
                                    description += " action_l1=%.4f" % metrics["action_l1"]
                                logger.info(description)
                                eval_payload = {
                                    "eval/val_loss": float(metrics["val_loss"]),
                                    "eval/psnr_rg": float(metrics["psnr_rg"]),
                                    "eval/ssim_rg": float(metrics["ssim_rg"]),
                                    "eval/psnr_rd": float(metrics["psnr_rd"]),
                                    "eval/ssim_rd": float(metrics["ssim_rd"]),
                                    "eval/psnr_dg": float(metrics["psnr_dg"]),
                                    "eval/ssim_dg": float(metrics["ssim_dg"]),
                                }
                                if "action_l2" in metrics:
                                    eval_payload["eval/action_l2"] = float(metrics["action_l2"])
                                if "action_l1" in metrics:
                                    eval_payload["eval/action_l1"] = float(metrics["action_l1"])
                            self._wandb_log(eval_payload)

                    if self.save_every > 0 and self.global_step % self.save_every == 0:
                        ckpt_info = self.save_checkpoint()
                        if self.accelerator.is_main_process:
                            logger.info(
                                "[ckpt] step=%d weights=%s state=%s",
                                self.global_step,
                                ckpt_info["weights_path"],
                                ckpt_info["state_path"],
                            )

                    if self.global_step >= self.max_steps:
                        if self.save_every > 0:
                            ckpt_info = self.save_checkpoint()
                            if self.accelerator.is_main_process:
                                logger.info(
                                    "[done] max_steps reached step=%d weights=%s state=%s",
                                    self.global_step,
                                    ckpt_info["weights_path"],
                                    ckpt_info["state_path"],
                                )
                        else:
                            self.accelerator.wait_for_everyone()
                            if self.accelerator.is_main_process:
                                logger.info(
                                    "[done] max_steps reached step=%d; checkpoint saving disabled (save_every=0)",
                                    self.global_step,
                                )
                        return

        if self.save_every > 0:
            ckpt_info = self.save_checkpoint()
            if self.accelerator.is_main_process:
                logger.info(
                    "[done] training finished step=%d weights=%s state=%s",
                    self.global_step,
                    ckpt_info["weights_path"],
                    ckpt_info["state_path"],
                )
        else:
            self.accelerator.wait_for_everyone()
            if self.accelerator.is_main_process:
                logger.info(
                    "[done] training finished step=%d; checkpoint saving disabled (save_every=0)",
                    self.global_step,
                )
        
