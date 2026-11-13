"""Fail closed when resuming a FP32 ZeRO-1 state into BF16 training."""

from pathlib import Path

import torch
import torch.distributed as dist


def _compare(actual, saved, name):
    if isinstance(saved, torch.Tensor):
        if not isinstance(actual, torch.Tensor) or actual.shape != saved.shape or actual.dtype != saved.dtype:
            raise ValueError(f"{name}: tensor shape/dtype mismatch")
        actual = actual.detach().reshape(-1)
        saved = saved.detach().reshape(-1)
        for offset in range(0, saved.numel(), 1048576):
            a = actual[offset:offset + 1048576].cpu()
            b = saved[offset:offset + 1048576].cpu()
            if not torch.isfinite(a).all() or not torch.isfinite(b).all() or not torch.equal(a, b):
                raise ValueError(f"{name}: non-finite or unequal values at chunk {offset}")
    elif isinstance(saved, dict):
        if not isinstance(actual, dict) or list(actual) != list(saved):
            raise ValueError(f"{name}: keys/order mismatch")
        for key in saved:
            _compare(actual[key], saved[key], f"{name}.{key}")
    elif isinstance(saved, (list, tuple)):
        if not isinstance(actual, (list, tuple)) or len(actual) != len(saved):
            raise ValueError(f"{name}: sequence length mismatch")
        for index, (a, b) in enumerate(zip(actual, saved)):
            _compare(a, b, f"{name}[{index}]")
    elif actual != saved:
        raise ValueError(f"{name}: {actual!r} != {saved!r}")


def _check_zero_state(zero, saved, rank):
    current = zero.state_dict()
    for key in ("zero_stage", "partition_count", "group_paddings", "param_slice_mappings",
                "base_optimizer_state", "single_partition_of_fp32_groups"):
        _compare(current[key], saved[key], key)
    if int(current["zero_stage"]) != 1 or zero.dynamic_loss_scale:
        raise ValueError("Audit requires ZeRO-1 without dynamic loss scaling")
    if len(zero.parallel_partitioned_bit16_groups) != len(saved["single_partition_of_fp32_groups"]):
        raise ValueError("Model/master parameter group count differs")
    for index, master in enumerate(saved["single_partition_of_fp32_groups"]):
        if master.dtype != torch.float32:
            raise ValueError("Checkpoint master weights must be FP32")
        live = zero.parallel_partitioned_bit16_groups[index][rank].detach().reshape(-1)
        if live.dtype != torch.bfloat16 or live.numel() < master.numel():
            raise ValueError("Model partition is not BF16 or is too short")
        _compare(live[:master.numel()], master.reshape(-1).to(torch.bfloat16),
                 f"bf16_model_partition[{index}]")


def audit_bf16_resume(engine, scheduler, state_dir, rank, max_grad_norm):
    """Audit all ranks before permitting training; do not update model weights."""
    error = None
    old_clip = None
    try:
        if not engine.bfloat16_enabled() or engine.fp16_enabled():
            raise ValueError("Audit requires BF16 enabled and FP16 disabled")
        if not engine.zero_load_from_fp32_weights():
            raise ValueError("load_from_fp32_weights must be true")
        state_dir = Path(state_dir)
        tag = (state_dir / "latest").read_text().strip()
        candidates = [state_dir / tag / f"{prefix}zero_pp_rank_{rank}_mp_rank_00_optim_states.pt"
                      for prefix in ("bf16_", "")]
        shards = [p for p in candidates if p.is_file()]
        if len(shards) != 1:
            raise ValueError(f"Expected one optimizer shard for rank {rank}, found {shards}")
        saved = torch.load(shards[0], map_location="cpu", weights_only=False)["optimizer_state_dict"]
        _check_zero_state(engine.optimizer, saved, rank)
        _compare(scheduler.state_dict(),
                 torch.load(state_dir / "scheduler.bin", map_location="cpu", weights_only=False),
                 "scheduler")
        # load_state_dict restores clip_grad from the old checkpoint too.
        old_clip = engine.optimizer.clip_grad
        engine.optimizer.clip_grad = float(max_grad_norm)
        if engine.optimizer.clip_grad != 1.0:
            raise ValueError("This recovery recipe requires actual clipping of 1.0")
    except Exception as exc:
        error = f"rank={rank} {type(exc).__name__}: {exc}"
    if dist.is_initialized():
        errors = [None] * dist.get_world_size()
        dist.all_gather_object(errors, error)
    else:
        errors = [error]
    failures = [item for item in errors if item is not None]
    if failures:
        raise RuntimeError("BF16_RESUME_AUDIT_FAILED: " + "; ".join(failures))
    print(f"BF16_RESUME_AUDIT_OK rank={rank} masters=exact adam=exact mapping=exact "
          f"model=bf16_cast scheduler=exact clip_grad={old_clip}->1.0", flush=True)
