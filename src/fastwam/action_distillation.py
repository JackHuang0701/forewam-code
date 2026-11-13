"""Action-only step consistency distillation for FastWAM."""

from __future__ import annotations

from typing import Optional

import torch


class ActionStepDistiller:
    """Build a compressed action target while keeping the video path frozen."""

    def __init__(
        self,
        teacher_action: torch.nn.Module,
        target_action: torch.nn.Module,
        *,
        teacher_inference_steps: int = 10,
        student_inference_steps: int = 2,
        consistency_weight: float = 1.0,
        native_weight: float = 0.1,
        huber_c: float = 1e-3,
    ):
        if teacher_inference_steps != 10:
            raise ValueError("Action distillation currently requires teacher_inference_steps=10.")
        if student_inference_steps not in (1, 2):
            raise ValueError("Action distillation currently requires student_inference_steps=1 or 2.")
        if teacher_inference_steps % student_inference_steps != 0:
            raise ValueError("Teacher steps must be divisible by student steps.")
        if consistency_weight < 0 or native_weight < 0 or huber_c <= 0:
            raise ValueError("Distillation loss weights must be non-negative and huber_c must be positive.")

        self.teacher_action = teacher_action
        self.target_action = target_action
        self.teacher_inference_steps = int(teacher_inference_steps)
        self.student_inference_steps = int(student_inference_steps)
        self.consistency_weight = float(consistency_weight)
        self.native_weight = float(native_weight)
        self.huber_c = float(huber_c)

        for module in (self.teacher_action, self.target_action):
            module.requires_grad_(False)
            module.eval()

    @staticmethod
    def _detach_cache(cache):
        return [
            {key: value.detach() for key, value in layer_cache.items()}
            for layer_cache in cache
        ]

    @staticmethod
    def _masked_mean(values: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        valid = valid.to(device=values.device, dtype=values.dtype)
        valid = valid.expand_as(values)
        denominator = valid.sum().clamp(min=1.0)
        return (values * valid).sum() / denominator

    @staticmethod
    def _masked_per_sample_mean(values: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        valid = valid.to(device=values.device, dtype=values.dtype).expand_as(values)
        numerator = (values * valid).flatten(1).sum(dim=1)
        denominator = valid.flatten(1).sum(dim=1).clamp(min=1.0)
        return numerator / denominator

    def _prefill_video_cache(self, model, inputs):
        if str(getattr(model, "dynamics_placement", "video")).strip().lower() == "action":
            raise ValueError("Action distillation does not support action-side dynamics placement.")
        if bool(getattr(model, "action_reads_future_video_kv", False)):
            raise ValueError("Action distillation only supports plain first-frame video K/V cache.")

        first_frame_latents = inputs["first_frame_latents"]
        if first_frame_latents is None:
            raise ValueError(
                "Action distillation requires `first_frame_latents`; enable the model's fused image latent path."
            )

        action = inputs["action"]
        context = inputs["context"]
        context_mask = inputs["context_mask"]
        fuse_flag = bool(inputs["fuse_vae_embedding_in_latents"])
        timestep_video = torch.zeros(
            (first_frame_latents.shape[0],),
            device=first_frame_latents.device,
            dtype=first_frame_latents.dtype,
        )
        video_pre = model.video_expert.pre_dit(
            x=first_frame_latents,
            timestep=timestep_video,
            context=context,
            context_mask=context_mask,
            action=None,
            fuse_vae_embedding_in_latents=fuse_flag,
        )
        video_pre = model._augment_video_pre_with_registers(video_pre)
        video_seq_len = int(video_pre["tokens"].shape[1])
        tokens_per_frame = int(video_pre["meta"]["tokens_per_frame"])
        register_layout = model._video_register_layout(video_pre)
        attention_mask = model._build_mot_attention_mask(
            video_seq_len=video_seq_len,
            action_seq_len=int(action.shape[1]),
            video_tokens_per_frame=tokens_per_frame,
            device=video_pre["tokens"].device,
            register_layout=register_layout,
        )
        video_kv_cache = model.mot.prefill_video_cache(
            video_tokens=video_pre["tokens"],
            video_freqs=video_pre["freqs"],
            video_t_mod=video_pre["t_mod"],
            video_context_payload={
                "context": video_pre["context"],
                "mask": video_pre["context_mask"],
            },
            video_attention_mask=attention_mask[:video_seq_len, :video_seq_len],
        )
        return (
            self._detach_cache(video_kv_cache),
            attention_mask,
            video_seq_len,
            video_seq_len,
        )

    def __call__(self, model, sample, *, interval_idx: Optional[int] = None):
        # VAE, text and video prefill are frozen; only the later action forward builds a graph.
        raw_model = model.module if hasattr(model, "module") else model
        online_forward_model = model if hasattr(model, "_predict_action_noise_with_cache") else raw_model
        with torch.no_grad():
            inputs = raw_model.build_inputs(sample, tiled=False)
            video_kv_cache, attention_mask, video_seq_len, trace_video_seq_len = (
                self._prefill_video_cache(raw_model, inputs)
            )

        clean_action = inputs["action"]
        batch_size = int(clean_action.shape[0])
        device = clean_action.device
        action_dtype = clean_action.dtype
        train_scheduler = raw_model.train_action_scheduler
        infer_scheduler = raw_model.infer_action_scheduler
        sigma_nodes = infer_scheduler.build_sigma_nodes(
            num_inference_steps=self.teacher_inference_steps,
            device=device,
            dtype=torch.float32,
        )

        if interval_idx is None:
            interval_idx = int(torch.randint(0, self.student_inference_steps, (1,), device=device).item())
        if interval_idx < 0 or interval_idx >= self.student_inference_steps:
            raise ValueError(
                f"`interval_idx` must be in [0, {self.student_inference_steps}), got {interval_idx}."
            )
        fine_stride = self.teacher_inference_steps // self.student_inference_steps
        start_idx = interval_idx * fine_stride
        end_idx = start_idx + fine_stride
        sigma_start = sigma_nodes[start_idx].to(device=device, dtype=action_dtype)
        sigma_end = sigma_nodes[end_idx].to(device=device, dtype=action_dtype)

        noise = torch.randn_like(clean_action)
        action_start = (1.0 - sigma_start) * clean_action + sigma_start * noise
        action_state = action_start.clone()

        with torch.no_grad():
            for step_idx in range(start_idx, end_idx):
                timestep = torch.full(
                    (batch_size,),
                    float(sigma_nodes[step_idx].item() * train_scheduler.num_train_timesteps),
                    device=device,
                    dtype=action_dtype,
                )
                velocity = raw_model._predict_action_noise_with_cache(
                    latents_action=action_state,
                    timestep_action=timestep,
                    context=inputs["context"],
                    context_mask=inputs["context_mask"],
                    video_kv_cache=video_kv_cache,
                    attention_mask=attention_mask,
                    video_seq_len=video_seq_len,
                    trace_video_seq_len=trace_video_seq_len,
                    action_branch=self.teacher_action,
                )
                delta = sigma_nodes[step_idx + 1] - sigma_nodes[step_idx]
                action_state = action_state + velocity * delta.to(device=device, dtype=action_dtype)
            action_end = action_state.detach()

        timestep_start = torch.full(
            (batch_size,),
            float(sigma_start.item() * train_scheduler.num_train_timesteps),
            device=device,
            dtype=action_dtype,
        )
        timestep_end = torch.full(
            (batch_size,),
            float(sigma_end.item() * train_scheduler.num_train_timesteps),
            device=device,
            dtype=action_dtype,
        )

        online_velocity = online_forward_model._predict_action_noise_with_cache(
            latents_action=action_start,
            timestep_action=timestep_start,
            context=inputs["context"],
            context_mask=inputs["context_mask"],
            video_kv_cache=video_kv_cache,
            attention_mask=attention_mask,
            video_seq_len=video_seq_len,
            trace_video_seq_len=trace_video_seq_len,
        )
        with torch.no_grad():
            target_velocity = raw_model._predict_action_noise_with_cache(
                latents_action=action_end,
                timestep_action=timestep_end,
                context=inputs["context"],
                context_mask=inputs["context_mask"],
                video_kv_cache=video_kv_cache,
                attention_mask=attention_mask,
                video_seq_len=video_seq_len,
                trace_video_seq_len=trace_video_seq_len,
                action_branch=self.target_action,
            )

        x0_online = action_start - sigma_start * online_velocity
        x0_target = action_end - sigma_end * target_velocity

        action_is_pad = inputs.get("action_is_pad")
        if action_is_pad is None:
            valid = torch.ones(clean_action.shape[:2], device=device, dtype=torch.bool).unsqueeze(-1)
        else:
            valid = (~action_is_pad).unsqueeze(-1)

        diff = (x0_online.float() - x0_target.float())
        consistency_values = torch.sqrt(diff.square() + self.huber_c**2) - self.huber_c
        consistency_loss = self._masked_mean(consistency_values, valid)

        native_target = train_scheduler.training_target(clean_action, noise, timestep_start)
        native_values = (online_velocity.float() - native_target.float()).square()
        native_per_sample = self._masked_per_sample_mean(native_values, valid)
        native_weight = train_scheduler.training_weight(timestep_start).to(native_per_sample)
        native_loss = (native_per_sample * native_weight).mean()

        loss = self.consistency_weight * consistency_loss + self.native_weight * native_loss
        return loss, {
            "loss_consistency": consistency_loss.detach(),
            "loss_native": native_loss.detach(),
            "distill_interval": float(interval_idx),
        }


class ActionMacroTrajectoryDistiller(ActionStepDistiller):
    """Distill explicit teacher trajectory anchors for V2 macro Euler steps.

    This class intentionally does not call the V1 target branch.  The frozen
    teacher supplies states at anchors 0, 8, and 10; the online branch learns
    the average velocity that reproduces each macro endpoint.
    """

    def __init__(
        self,
        teacher_action: torch.nn.Module,
        target_action: torch.nn.Module,
        *,
        teacher_inference_steps: int = 10,
        student_inference_steps: int = 2,
        teacher_sigma_shift: float = 5.0,
        student_anchor_indices: tuple[int, int, int] = (0, 8, 10),
        macro_velocity_weight: float = 1.0,
        distribution_matching_weight: float = 0.0,
        closed_loop_weight: float = 0.0,
        native_weight: float = 0.0,
        huber_c: float = 1e-3,
    ):
        if teacher_inference_steps != 10 or student_inference_steps != 2:
            raise ValueError("V2 requires teacher_inference_steps=10 and student_inference_steps=2.")
        anchors = tuple(int(index) for index in student_anchor_indices)
        if anchors != (0, 8, 10):
            raise ValueError(f"V2 requires student_anchor_indices=[0, 8, 10], got {anchors}.")
        if (
            teacher_sigma_shift <= 0
            or macro_velocity_weight < 0
            or distribution_matching_weight < 0
            or closed_loop_weight < 0
            or native_weight < 0
            or huber_c <= 0
        ):
            raise ValueError("V2 sigma shift and loss weights must be non-negative; huber_c must be positive.")

        # Reuse V1's branch freezing and cache helpers without its objective.
        super().__init__(
            teacher_action,
            target_action,
            teacher_inference_steps=teacher_inference_steps,
            student_inference_steps=student_inference_steps,
            consistency_weight=0.0,
            native_weight=0.0,
            huber_c=huber_c,
        )
        self.teacher_sigma_shift = float(teacher_sigma_shift)
        self.student_anchor_indices = anchors
        self.macro_velocity_weight = float(macro_velocity_weight)
        self.distribution_matching_weight = float(distribution_matching_weight)
        self.closed_loop_weight = float(closed_loop_weight)
        self.native_weight = float(native_weight)

    def __call__(self, model, sample, *, interval_idx: Optional[int] = None):
        del interval_idx
        raw_model = model.module if hasattr(model, "module") else model
        online_forward_model = model if hasattr(model, "_predict_action_noise_with_cache") else raw_model
        with torch.no_grad():
            inputs = raw_model.build_inputs(sample, tiled=False)
            video_kv_cache, attention_mask, video_seq_len, trace_video_seq_len = (
                self._prefill_video_cache(raw_model, inputs)
            )

        clean_action = inputs["action"]
        batch_size = int(clean_action.shape[0])
        device = clean_action.device
        action_dtype = clean_action.dtype
        scheduler = raw_model.infer_action_scheduler
        sigma_nodes = scheduler.build_sigma_nodes(
            num_inference_steps=self.teacher_inference_steps,
            device=device,
            dtype=torch.float32,
            shift_override=self.teacher_sigma_shift,
        )
        anchor_tensor = torch.tensor(self.student_anchor_indices, device=device, dtype=torch.long)
        anchor_sigmas = sigma_nodes.index_select(0, anchor_tensor)

        action_is_pad = inputs.get("action_is_pad")
        if action_is_pad is None:
            valid = torch.ones(clean_action.shape[:2], device=device, dtype=torch.bool).unsqueeze(-1)
        else:
            valid = (~action_is_pad).unsqueeze(-1).to(device=device)
        noise = torch.randn_like(clean_action)
        noise = torch.where(valid, noise, torch.zeros_like(noise))
        sigma0 = anchor_sigmas[0].to(device=device, dtype=action_dtype)
        action_state = (1.0 - sigma0) * clean_action + sigma0 * noise
        action_state = torch.where(valid, action_state, torch.zeros_like(action_state))
        teacher_states = {0: action_state.detach()}

        with torch.no_grad():
            for step_idx in range(self.teacher_inference_steps):
                timestep = torch.full(
                    (batch_size,),
                    float(sigma_nodes[step_idx].item() * raw_model.train_action_scheduler.num_train_timesteps),
                    device=device,
                    dtype=action_dtype,
                )
                velocity = raw_model._predict_action_noise_with_cache(
                    latents_action=action_state,
                    timestep_action=timestep,
                    context=inputs["context"],
                    context_mask=inputs["context_mask"],
                    video_kv_cache=video_kv_cache,
                    attention_mask=attention_mask,
                    video_seq_len=video_seq_len,
                    trace_video_seq_len=trace_video_seq_len,
                    action_branch=self.teacher_action,
                )
                delta = sigma_nodes[step_idx + 1] - sigma_nodes[step_idx]
                action_state = action_state + velocity * delta.to(device=device, dtype=action_dtype)
                action_state = torch.where(valid, action_state, torch.zeros_like(action_state))
                if step_idx + 1 in self.student_anchor_indices[1:]:
                    teacher_states[step_idx + 1] = action_state.detach()

        if set(teacher_states) != set(self.student_anchor_indices):
            raise RuntimeError(f"Teacher trajectory did not produce V2 anchors: {sorted(teacher_states)}")
        delta0 = (anchor_sigmas[1].float() - anchor_sigmas[0].float())
        delta1 = (anchor_sigmas[2].float() - anchor_sigmas[1].float())
        if abs(float(delta0.item())) < 1e-8 or abs(float(delta1.item())) < 1e-8:
            raise ValueError("V2 macro interval delta is too small.")
        v_macro0 = (teacher_states[8].float() - teacher_states[0].float()) / delta0
        v_macro1 = (teacher_states[10].float() - teacher_states[8].float()) / delta1

        def _timestep(sigma: torch.Tensor) -> torch.Tensor:
            return torch.full(
                (batch_size,),
                float(sigma.item() * raw_model.train_action_scheduler.num_train_timesteps),
                device=device,
                dtype=action_dtype,
            )

        online_v0 = online_forward_model._predict_action_noise_with_cache(
            latents_action=teacher_states[0],
            timestep_action=_timestep(anchor_sigmas[0]),
            context=inputs["context"],
            context_mask=inputs["context_mask"],
            video_kv_cache=video_kv_cache,
            attention_mask=attention_mask,
            video_seq_len=video_seq_len,
            trace_video_seq_len=trace_video_seq_len,
        )
        online_v1 = online_forward_model._predict_action_noise_with_cache(
            latents_action=teacher_states[8],
            timestep_action=_timestep(anchor_sigmas[1]),
            context=inputs["context"],
            context_mask=inputs["context_mask"],
            video_kv_cache=video_kv_cache,
            attention_mask=attention_mask,
            video_seq_len=video_seq_len,
            trace_video_seq_len=trace_video_seq_len,
        )

        def _huber(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
            diff = prediction.float() - target.detach().float()
            values = torch.sqrt(diff.square() + self.huber_c**2) - self.huber_c
            return self._masked_mean(values, valid)

        loss0 = _huber(online_v0, v_macro0)
        loss1 = _huber(online_v1, v_macro1)
        loss = self.macro_velocity_weight * 0.5 * (loss0 + loss1)
        # Keep the first Student endpoint attached: V3's closed-loop loss must
        # train both the first and second macro actions.
        student_end0 = self._mask_student_state(
            teacher_states[0].float() + delta0 * online_v0.float(),
            valid,
        )
        student_end1 = self._mask_student_state(
            teacher_states[8].float() + delta1 * online_v1.float(),
            valid,
        )
        with torch.no_grad():
            endpoint0 = self._masked_mean((student_end0 - teacher_states[8].float()).abs(), valid)
            endpoint1 = self._masked_mean((student_end1 - teacher_states[10].float()).abs(), valid)
        loss_dict = {
            "loss_macro_step0": loss0.detach(),
            "loss_macro_step1": loss1.detach(),
            "endpoint_l1_step0": endpoint0.detach(),
            "endpoint_l1_step1": endpoint1.detach(),
        }

        if self.closed_loop_weight > 0 or self.distribution_matching_weight > 0:
            # The second student step must see its own first-step state during
            # training; teacher-forced x8 remains the macro supervision target.
            closed_v1 = online_forward_model._predict_action_noise_with_cache(
                latents_action=student_end0.to(dtype=action_dtype),
                timestep_action=_timestep(anchor_sigmas[1]),
                context=inputs["context"],
                context_mask=inputs["context_mask"],
                video_kv_cache=video_kv_cache,
                attention_mask=attention_mask,
                video_seq_len=video_seq_len,
                trace_video_seq_len=trace_video_seq_len,
            )
            student_end1_closed = self._mask_student_state(
                student_end0 + delta1 * closed_v1.float(),
                valid,
            )
            closed_loop_loss = self._masked_mean(
                (student_end1_closed - teacher_states[10].float()).square(),
                valid,
            )
            loss = loss + self.closed_loop_weight * closed_loop_loss
            loss_dict["loss_closed_loop"] = closed_loop_loss.detach()

        if self.distribution_matching_weight > 0:
            # OneDP-inspired matching: compare teacher and student velocity on
            # a randomly diffused sample from the student's closed-loop action.
            distribution_scheduler = raw_model.train_action_scheduler
            distribution_timestep = distribution_scheduler.sample_training_t(
                batch_size=1,
                device=device,
                dtype=torch.float32,
            )[0]
            distribution_sigma = distribution_timestep / float(
                distribution_scheduler.num_train_timesteps
            )
            distribution_noise = torch.randn_like(student_end1_closed)
            distribution_sample = distribution_scheduler.add_noise(
                student_end1_closed.detach().to(dtype=action_dtype),
                distribution_noise.to(dtype=action_dtype),
                distribution_timestep,
            )
            distribution_timestep_action = torch.full(
                (batch_size,),
                float(distribution_timestep.item()),
                device=device,
                dtype=action_dtype,
            )
            distribution_student_v = online_forward_model._predict_action_noise_with_cache(
                latents_action=distribution_sample,
                timestep_action=distribution_timestep_action,
                context=inputs["context"],
                context_mask=inputs["context_mask"],
                video_kv_cache=video_kv_cache,
                attention_mask=attention_mask,
                video_seq_len=video_seq_len,
                trace_video_seq_len=trace_video_seq_len,
            )
            with torch.no_grad():
                distribution_teacher_v = raw_model._predict_action_noise_with_cache(
                    latents_action=distribution_sample,
                    timestep_action=distribution_timestep_action,
                    context=inputs["context"],
                    context_mask=inputs["context_mask"],
                    video_kv_cache=video_kv_cache,
                    attention_mask=attention_mask,
                    video_seq_len=video_seq_len,
                    trace_video_seq_len=trace_video_seq_len,
                    action_branch=self.teacher_action,
                )
            distribution_loss = self._masked_mean(
                (distribution_student_v.float() - distribution_teacher_v.float()).square(),
                valid,
            )
            loss = loss + self.distribution_matching_weight * distribution_loss
            loss_dict["loss_distribution_matching"] = distribution_loss.detach()
            loss_dict["distribution_sigma"] = distribution_sigma.detach()

        if self.native_weight > 0:
            native_timestep = _timestep(anchor_sigmas[0])
            native_target = raw_model.train_action_scheduler.training_target(
                clean_action,
                noise,
                native_timestep,
            )
            native_values = (online_v0.float() - native_target.float()).square()
            native_per_sample = self._masked_per_sample_mean(native_values, valid)
            native_weight = raw_model.train_action_scheduler.training_weight(native_timestep).to(native_per_sample)
            native_loss = (native_per_sample * native_weight).mean()
            loss = loss + self.native_weight * native_loss
            loss_dict["loss_native"] = native_loss.detach()

        return loss, loss_dict

    @staticmethod
    def _mask_student_state(state: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        """Hook for variants whose action attention must ignore padded states."""
        del valid
        return state


class ActionMacroFutureKVRegDDistiller(ActionMacroTrajectoryDistiller):
    """V3 two-step distillation for typed-D future-video-K/V policies.

    The teacher checkpoint was trained with the future-video substrate and
    typed dynamics registers.  The substrate is constructed once per batch,
    prefilling the shared video cache under ``no_grad``; only the online
    action branch receives a backward graph.
    """

    def __init__(
        self,
        teacher_action: torch.nn.Module,
        target_action: torch.nn.Module,
        *,
        teacher_inference_steps: int = 10,
        student_inference_steps: int = 2,
        teacher_sigma_shift: float = 5.0,
        student_anchor_indices: tuple[int, int, int] = (0, 8, 10),
        macro_velocity_weight: float = 1.0,
        distribution_matching_weight: float = 0.1,
        closed_loop_weight: float = 0.5,
        native_weight: float = 0.01,
        huber_c: float = 1e-3,
    ):
        super().__init__(
            teacher_action,
            target_action,
            teacher_inference_steps=teacher_inference_steps,
            student_inference_steps=student_inference_steps,
            teacher_sigma_shift=teacher_sigma_shift,
            student_anchor_indices=student_anchor_indices,
            macro_velocity_weight=macro_velocity_weight,
            distribution_matching_weight=distribution_matching_weight,
            closed_loop_weight=closed_loop_weight,
            native_weight=native_weight,
            huber_c=huber_c,
        )

    def _prefill_video_cache(self, model, inputs):
        if str(getattr(model, "dynamics_placement", "video")).strip().lower() == "action":
            raise ValueError("Action distillation does not support action-side dynamics placement.")
        if not bool(getattr(model, "action_reads_future_video_kv", False)):
            raise ValueError(
                "regD future-KV action distillation requires "
                "model.action_reads_future_video_kv=true."
            )
        if str(getattr(model, "register_slot_order", "CRDF")) != "CRFD":
            raise ValueError(
                "regD future-KV action distillation requires register_slot_order=CRFD."
            )
        if float(getattr(model, "future_video_kv_sigma", 1.0)) != 1.0:
            raise ValueError(
                "regD future-KV action distillation requires future_video_kv_sigma=1.0."
            )
        if not bool(getattr(model.mot, "typed_registers_enabled", False)):
            raise ValueError(
                "regD future-KV action distillation requires typed dynamics registers."
            )
        if int(getattr(model.mot, "num_dynamics_registers", 0)) != 16:
            raise ValueError(
                "regD future-KV action distillation requires 16 dynamics registers; "
                f"got {getattr(model.mot, 'num_dynamics_registers', 0)}."
            )

        input_latents = inputs.get("input_latents")
        first_frame_latents = inputs.get("first_frame_latents")
        if input_latents is None or first_frame_latents is None:
            raise ValueError(
                "regD future-KV action distillation requires encoded video and first-frame latents."
            )
        if input_latents.ndim != 5 or first_frame_latents.ndim != 5:
            raise ValueError("Future-KV latents must be 5D [B,C,T,H,W].")
        if int(input_latents.shape[2]) <= 1:
            raise ValueError("Future-KV action distillation requires at least one future latent frame.")

        # Match FastWAM's deployment substrate: keep the observed frame and
        # replace every future latent frame with fresh noise.
        substrate_latents = model._build_future_video_substrate_latents(
            first_frame_latents,
            input_latents.shape,
            rand_device=input_latents.device,
        )
        future_context = model._prefill_future_video_kv(
            latents_video=substrate_latents,
            action_seq_len=int(inputs["action"].shape[1]),
            context=inputs["context"],
            context_mask=inputs["context_mask"],
            fuse_vae_embedding_in_latents=bool(inputs["fuse_vae_embedding_in_latents"]),
        )
        video_kv_cache = self._detach_cache(future_context["video_kv_cache"])
        video_seq_len = int(future_context["video_seq_len"])
        register_layout = future_context.get("register_layout")
        trace_length = getattr(model, "_spatial_trace_video_seq_len", None)
        if callable(trace_length):
            trace_video_seq_len = trace_length(register_layout, video_seq_len)
        elif register_layout is None:
            trace_video_seq_len = video_seq_len
        else:
            slot_order = str(register_layout.get("slot_order", "CRDF")).strip().upper()
            trace_video_seq_len = (
                int(
                    register_layout.get(
                        "original_video_seq_len",
                        int(register_layout["c_len"]) + int(register_layout["f_len"]),
                    )
                )
                if slot_order == "CRFD"
                else int(register_layout["c_len"])
            )
        return (
            video_kv_cache,
            future_context["attention_mask"],
            video_seq_len,
            trace_video_seq_len,
        )

    @staticmethod
    def _mask_student_state(state: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        return torch.where(valid, state, torch.zeros_like(state))


class ActionOneStepMacroTrajectoryDistiller(ActionStepDistiller):
    """Distill the complete 10-step teacher trajectory into one action step."""

    def __init__(self, teacher_action, target_action, *, teacher_inference_steps=10,
                 student_inference_steps=1, teacher_sigma_shift=5.0,
                 student_anchor_indices=(0, 10), macro_velocity_weight=1.0, huber_c=1e-3):
        if teacher_inference_steps != 10 or student_inference_steps != 1:
            raise ValueError(
                "1-step action distillation requires teacher_inference_steps=10 and "
                "student_inference_steps=1."
            )
        anchors = tuple(int(index) for index in student_anchor_indices)
        if anchors != (0, 10):
            raise ValueError(f"1-step distillation requires student_anchor_indices=[0, 10], got {anchors}.")
        if teacher_sigma_shift <= 0 or macro_velocity_weight < 0 or huber_c <= 0:
            raise ValueError(
                "1-step action distillation sigma shift and huber_c must be positive; "
                "loss weight must be non-negative."
            )
        super().__init__(teacher_action, target_action,
                         teacher_inference_steps=10, student_inference_steps=1,
                         consistency_weight=0.0, native_weight=0.0, huber_c=huber_c)
        self.teacher_sigma_shift = float(teacher_sigma_shift)
        self.student_anchor_indices = anchors
        self.macro_velocity_weight = float(macro_velocity_weight)

    def __call__(self, model, sample, *, interval_idx=None):
        del interval_idx
        raw_model = model.module if hasattr(model, "module") else model
        online_forward_model = model if hasattr(model, "_predict_action_noise_with_cache") else raw_model
        with torch.no_grad():
            inputs = raw_model.build_inputs(sample, tiled=False)
            video_kv_cache, attention_mask, video_seq_len, trace_video_seq_len = (
                self._prefill_video_cache(raw_model, inputs)
            )
        clean_action = inputs["action"]
        batch_size = int(clean_action.shape[0])
        device = clean_action.device
        action_dtype = clean_action.dtype
        scheduler = raw_model.infer_action_scheduler
        sigma_nodes = scheduler.build_sigma_nodes(
            num_inference_steps=10, device=device, dtype=torch.float32,
            shift_override=self.teacher_sigma_shift,
        )
        action_is_pad = inputs.get("action_is_pad")
        valid = (torch.ones(clean_action.shape[:2], device=device, dtype=torch.bool).unsqueeze(-1)
                 if action_is_pad is None else (~action_is_pad).unsqueeze(-1).to(device=device))
        noise = torch.where(valid, torch.randn_like(clean_action), torch.zeros_like(clean_action))
        sigma_start = sigma_nodes[0].to(device=device, dtype=action_dtype)
        action_state = (1.0 - sigma_start) * clean_action + sigma_start * noise
        action_state = torch.where(valid, action_state, torch.zeros_like(action_state))
        teacher_start = action_state.detach()
        with torch.no_grad():
            for step_idx in range(10):
                timestep = torch.full(
                    (batch_size,), float(sigma_nodes[step_idx].item() * raw_model.train_action_scheduler.num_train_timesteps),
                    device=device, dtype=action_dtype,
                )
                velocity = raw_model._predict_action_noise_with_cache(
                    latents_action=action_state, timestep_action=timestep,
                    context=inputs["context"], context_mask=inputs["context_mask"],
                    video_kv_cache=video_kv_cache, attention_mask=attention_mask,
                    video_seq_len=video_seq_len, trace_video_seq_len=trace_video_seq_len,
                    action_branch=self.teacher_action,
                )
                delta = sigma_nodes[step_idx + 1] - sigma_nodes[step_idx]
                action_state = action_state + velocity * delta.to(device=device, dtype=action_dtype)
                action_state = torch.where(valid, action_state, torch.zeros_like(action_state))
        teacher_end = action_state.detach()
        delta_macro = sigma_nodes[10].float() - sigma_nodes[0].float()
        if abs(float(delta_macro.item())) < 1e-8:
            raise ValueError("1-step V2 macro interval delta is too small.")
        v_macro = (teacher_end.float() - teacher_start.float()) / delta_macro

        timestep_start = torch.full(
            (batch_size,), float(sigma_nodes[0].item() * raw_model.train_action_scheduler.num_train_timesteps),
            device=device, dtype=action_dtype,
        )
        online_velocity = online_forward_model._predict_action_noise_with_cache(
            latents_action=teacher_start, timestep_action=timestep_start,
            context=inputs["context"], context_mask=inputs["context_mask"],
            video_kv_cache=video_kv_cache, attention_mask=attention_mask,
            video_seq_len=video_seq_len, trace_video_seq_len=trace_video_seq_len,
        )
        diff = online_velocity.float() - v_macro.detach()
        values = torch.sqrt(diff.square() + self.huber_c**2) - self.huber_c
        valid_float = valid.to(device=values.device, dtype=values.dtype).expand_as(values)
        loss = self.macro_velocity_weight * (values * valid_float).sum() / valid_float.sum().clamp(min=1.0)
        with torch.no_grad():
            student_end = teacher_start.float() + delta_macro * online_velocity.float()
            endpoint_l1 = self._masked_mean((student_end - teacher_end.float()).abs(), valid)
        return loss, {"loss_macro_step0": loss.detach(), "endpoint_l1_step0": endpoint_l1.detach()}


class ActionOneStepMacroOneDPDistiller(ActionOneStepMacroTrajectoryDistiller):
    """Add OneDP distribution and native-flow losses to the 10-to-1 target."""

    def __init__(
        self,
        teacher_action: torch.nn.Module,
        target_action: torch.nn.Module,
        *,
        teacher_inference_steps: int = 10,
        student_inference_steps: int = 1,
        teacher_sigma_shift: float = 5.0,
        student_anchor_indices=(0, 10),
        macro_velocity_weight: float = 1.0,
        distribution_matching_weight: float = 0.1,
        native_weight: float = 0.01,
        huber_c: float = 1e-3,
    ):
        if distribution_matching_weight < 0 or native_weight < 0:
            raise ValueError("OneDP loss weights must be non-negative.")
        super().__init__(
            teacher_action,
            target_action,
            teacher_inference_steps=teacher_inference_steps,
            student_inference_steps=student_inference_steps,
            teacher_sigma_shift=teacher_sigma_shift,
            student_anchor_indices=student_anchor_indices,
            macro_velocity_weight=macro_velocity_weight,
            huber_c=huber_c,
        )
        self.distribution_matching_weight = float(distribution_matching_weight)
        self.native_weight = float(native_weight)

    def __call__(self, model, sample, *, interval_idx=None):
        del interval_idx
        raw_model = model.module if hasattr(model, "module") else model
        online_forward_model = model if hasattr(model, "_predict_action_noise_with_cache") else raw_model
        with torch.no_grad():
            inputs = raw_model.build_inputs(sample, tiled=False)
            video_kv_cache, attention_mask, video_seq_len, trace_video_seq_len = (
                self._prefill_video_cache(raw_model, inputs)
            )

        clean_action = inputs["action"]
        batch_size = int(clean_action.shape[0])
        device = clean_action.device
        action_dtype = clean_action.dtype
        scheduler = raw_model.infer_action_scheduler
        sigma_nodes = scheduler.build_sigma_nodes(
            num_inference_steps=10,
            device=device,
            dtype=torch.float32,
            shift_override=self.teacher_sigma_shift,
        )
        action_is_pad = inputs.get("action_is_pad")
        if action_is_pad is None:
            valid = torch.ones(clean_action.shape[:2], device=device, dtype=torch.bool).unsqueeze(-1)
        else:
            valid = (~action_is_pad).unsqueeze(-1).to(device=device)
        noise = torch.where(valid, torch.randn_like(clean_action), torch.zeros_like(clean_action))
        sigma_start = sigma_nodes[0].to(device=device, dtype=action_dtype)
        action_state = (1.0 - sigma_start) * clean_action + sigma_start * noise
        action_state = torch.where(valid, action_state, torch.zeros_like(action_state))
        teacher_start = action_state.detach()

        with torch.no_grad():
            for step_idx in range(10):
                timestep = torch.full(
                    (batch_size,),
                    float(sigma_nodes[step_idx].item() * raw_model.train_action_scheduler.num_train_timesteps),
                    device=device,
                    dtype=action_dtype,
                )
                velocity = raw_model._predict_action_noise_with_cache(
                    latents_action=action_state,
                    timestep_action=timestep,
                    context=inputs["context"],
                    context_mask=inputs["context_mask"],
                    video_kv_cache=video_kv_cache,
                    attention_mask=attention_mask,
                    video_seq_len=video_seq_len,
                    trace_video_seq_len=trace_video_seq_len,
                    action_branch=self.teacher_action,
                )
                delta = sigma_nodes[step_idx + 1] - sigma_nodes[step_idx]
                action_state = action_state + velocity * delta.to(device=device, dtype=action_dtype)
                action_state = torch.where(valid, action_state, torch.zeros_like(action_state))
        teacher_end = action_state.detach()

        delta_macro = sigma_nodes[10].float() - sigma_nodes[0].float()
        if abs(float(delta_macro.item())) < 1e-8:
            raise ValueError("OneDP 1-step macro interval delta is too small.")
        v_macro = (teacher_end.float() - teacher_start.float()) / delta_macro

        def _timestep(sigma: torch.Tensor) -> torch.Tensor:
            return torch.full(
                (batch_size,),
                float(sigma.item() * raw_model.train_action_scheduler.num_train_timesteps),
                device=device,
                dtype=action_dtype,
            )

        online_v0 = online_forward_model._predict_action_noise_with_cache(
            latents_action=teacher_start,
            timestep_action=_timestep(sigma_nodes[0]),
            context=inputs["context"],
            context_mask=inputs["context_mask"],
            video_kv_cache=video_kv_cache,
            attention_mask=attention_mask,
            video_seq_len=video_seq_len,
            trace_video_seq_len=trace_video_seq_len,
        )
        diff = online_v0.float() - v_macro.detach()
        values = torch.sqrt(diff.square() + self.huber_c**2) - self.huber_c
        valid_float = valid.to(device=values.device, dtype=values.dtype).expand_as(values)
        loss = self.macro_velocity_weight * (values * valid_float).sum() / valid_float.sum().clamp(min=1.0)
        student_end = teacher_start.float() + delta_macro * online_v0.float()
        # Keep padded action tokens out of the distribution-matching input as
        # well as out of the scalar losses.  Otherwise random padded content
        # can leak through the action self-attention into valid tokens.
        student_end = torch.where(valid, student_end, torch.zeros_like(student_end))
        loss_dict = {
            "loss_macro_step0": loss.detach(),
            "endpoint_l1_step0": self._masked_mean(
                (student_end - teacher_end.float()).abs(), valid
            ).detach(),
        }

        if self.distribution_matching_weight > 0:
            distribution_scheduler = raw_model.train_action_scheduler
            distribution_timestep = distribution_scheduler.sample_training_t(
                batch_size=1,
                device=device,
                dtype=torch.float32,
            )[0]
            distribution_sigma = distribution_timestep / float(distribution_scheduler.num_train_timesteps)
            distribution_noise = torch.randn_like(student_end)
            distribution_sample = distribution_scheduler.add_noise(
                student_end.detach().to(dtype=action_dtype),
                distribution_noise.to(dtype=action_dtype),
                distribution_timestep,
            )
            distribution_sample = torch.where(
                valid,
                distribution_sample,
                torch.zeros_like(distribution_sample),
            )
            distribution_timestep_action = torch.full(
                (batch_size,),
                float(distribution_timestep.item()),
                device=device,
                dtype=action_dtype,
            )
            distribution_student_v = online_forward_model._predict_action_noise_with_cache(
                latents_action=distribution_sample,
                timestep_action=distribution_timestep_action,
                context=inputs["context"],
                context_mask=inputs["context_mask"],
                video_kv_cache=video_kv_cache,
                attention_mask=attention_mask,
                video_seq_len=video_seq_len,
                trace_video_seq_len=trace_video_seq_len,
            )
            with torch.no_grad():
                distribution_teacher_v = raw_model._predict_action_noise_with_cache(
                    latents_action=distribution_sample,
                    timestep_action=distribution_timestep_action,
                    context=inputs["context"],
                    context_mask=inputs["context_mask"],
                    video_kv_cache=video_kv_cache,
                    attention_mask=attention_mask,
                    video_seq_len=video_seq_len,
                    trace_video_seq_len=trace_video_seq_len,
                    action_branch=self.teacher_action,
                )
            distribution_loss = self._masked_mean(
                (distribution_student_v.float() - distribution_teacher_v.float()).square(),
                valid,
            )
            loss = loss + self.distribution_matching_weight * distribution_loss
            loss_dict["loss_distribution_matching"] = distribution_loss.detach()
            loss_dict["distribution_sigma"] = distribution_sigma.detach()

        if self.native_weight > 0:
            native_timestep = _timestep(sigma_nodes[0])
            native_target = raw_model.train_action_scheduler.training_target(
                clean_action,
                noise,
                native_timestep,
            )
            native_values = (online_v0.float() - native_target.float()).square()
            native_per_sample = self._masked_per_sample_mean(native_values, valid)
            native_weight = raw_model.train_action_scheduler.training_weight(native_timestep).to(native_per_sample)
            native_loss = (native_per_sample * native_weight).mean()
            loss = loss + self.native_weight * native_loss
            loss_dict["loss_native"] = native_loss.detach()

        return loss, loss_dict
