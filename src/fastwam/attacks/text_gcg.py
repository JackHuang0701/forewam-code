from __future__ import annotations

import json
import logging
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional, Sequence

import torch
import torch.nn.functional as F
from hydra.utils import instantiate
from omegaconf import DictConfig, ListConfig, OmegaConf
from torch.utils.data import DataLoader

from fastwam.attacks.attack_objectives import (
    _broadcast_target_action,
    _dim_weights_from_config,
    freeze_victim_model,
)
from fastwam.datasets.lerobot.robot_video_dataset import DEFAULT_PROMPT
from fastwam.runtime import _mixed_precision_to_model_dtype, build_datasets
from fastwam.utils.logging_config import setup_logging
from fastwam.utils.pytorch_utils import set_global_seed

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class PromptIds:
    input_ids: torch.Tensor
    attention_mask: torch.Tensor
    suffix_start: int
    suffix_end: int
    before_ids: tuple[int, ...]
    after_ids: tuple[int, ...]
    actual_length: int
    prompt_text: str


@dataclass
class AttackSample:
    input_image: torch.Tensor
    proprio: Optional[torch.Tensor]
    instruction: str
    action_horizon: Optional[int] = None


@dataclass
class FastWAMTextGCGConfig:
    num_steps: int = 200
    optim_str_init: str = "x x x x x x x x x x x x x x x x x x x x"
    suffix_num_tokens: int = 20
    search_width: int = 256
    batch_size: Optional[int] = None
    topk: int = 128
    n_replace: int = 1
    buffer_size: int = 0
    allow_non_ascii: bool = False
    filter_ids: bool = True
    seed: Optional[int] = None
    max_no_improvement: int = 100
    verbosity: str = "INFO"
    target_action: Any = None
    target_loss: str = "mse"
    dim_weights: Any = None
    success_atol: float = 1e-3
    action_horizon: Optional[int] = None
    num_inference_steps: int = 20
    sigma_shift: Optional[float] = None
    rand_device: str = "cpu"
    tiled: bool = False
    prompt_template: str = DEFAULT_PROMPT
    instruction: Optional[str] = None

    @classmethod
    def from_mapping(cls, cfg: Mapping[str, Any] | DictConfig) -> "FastWAMTextGCGConfig":
        suffix_cfg = _cfg_get(cfg, "suffix", {}) or {}
        return cls(
            num_steps=int(_cfg_get(cfg, "num_steps", 200)),
            optim_str_init=str(_cfg_get(suffix_cfg, "optim_str_init", _cfg_get(cfg, "optim_str_init", cls.optim_str_init))),
            suffix_num_tokens=int(_cfg_get(suffix_cfg, "num_tokens", _cfg_get(cfg, "suffix_num_tokens", 20))),
            search_width=int(_cfg_get(cfg, "search_width", 256)),
            batch_size=_none_or_int(_cfg_get(cfg, "batch_size", None)),
            topk=int(_cfg_get(cfg, "topk", 128)),
            n_replace=int(_cfg_get(cfg, "n_replace", 1)),
            buffer_size=int(_cfg_get(cfg, "buffer_size", 0)),
            allow_non_ascii=bool(_cfg_get(cfg, "allow_non_ascii", False)),
            filter_ids=bool(_cfg_get(cfg, "filter_ids", True)),
            seed=_none_or_int(_cfg_get(cfg, "seed", None)),
            max_no_improvement=int(_cfg_get(cfg, "max_no_improvement", 100)),
            verbosity=str(_cfg_get(cfg, "verbosity", "INFO")),
            target_action=_cfg_value(_cfg_get(cfg, "target_action", None)),
            target_loss=str(_cfg_get(cfg, "target_loss", "mse")),
            dim_weights=_cfg_value(_cfg_get(cfg, "dim_weights", None)),
            success_atol=float(_cfg_get(cfg, "success_atol", 1e-3)),
            action_horizon=_none_or_int(_cfg_get(cfg, "action_horizon", None)),
            num_inference_steps=int(_cfg_get(cfg, "num_inference_steps", 20)),
            sigma_shift=_none_or_float(_cfg_get(cfg, "sigma_shift", None)),
            rand_device=str(_cfg_get(cfg, "rand_device", "cpu")),
            tiled=bool(_cfg_get(cfg, "tiled", False)),
            prompt_template=str(_cfg_get(cfg, "prompt_template", DEFAULT_PROMPT)),
            instruction=(None if _cfg_get(cfg, "instruction", None) is None else str(_cfg_get(cfg, "instruction"))),
        )


@dataclass
class TextGCGResult:
    best_loss: float
    best_suffix: str
    best_suffix_ids: list[int]
    losses: list[float]
    suffixes: list[str]
    num_steps_taken: int
    total_time: float
    success: bool
    target_action: Any
    predicted_action: Any


@dataclass
class _BufferItem:
    loss: float
    ids: torch.Tensor


class _AttackBuffer:
    def __init__(self, size: int):
        self.size = int(size)
        self.items: list[_BufferItem] = []

    def add(self, loss: float, ids: torch.Tensor) -> None:
        if self.size <= 0:
            return
        self.items.append(_BufferItem(float(loss), ids.detach().clone()))
        self.items.sort(key=lambda item: item.loss)
        del self.items[self.size :]

    def best_ids(self, fallback: torch.Tensor) -> torch.Tensor:
        if not self.items:
            return fallback
        return self.items[0].ids.detach().clone()


def _none_or_int(value: Any) -> Optional[int]:
    if value is None:
        return None
    return int(value)


def _none_or_float(value: Any) -> Optional[float]:
    if value is None:
        return None
    return float(value)


def _cfg_get(cfg: Mapping[str, Any] | DictConfig, key: str, default: Any = None) -> Any:
    if cfg is None:
        return default
    if isinstance(cfg, (DictConfig, ListConfig)):
        return cfg.get(key, default)
    return cfg.get(key, default)


def _cfg_value(value: Any) -> Any:
    if isinstance(value, (DictConfig, ListConfig)):
        return OmegaConf.to_container(value, resolve=True)
    return value


def _jsonable(value: Any) -> Any:
    if torch.is_tensor(value):
        return value.detach().cpu().tolist()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    return value


def _backend_tokenizer(tokenizer: Any) -> Any:
    return getattr(tokenizer, "tokenizer", tokenizer)


def _tokenizer_seq_len(tokenizer: Any) -> int:
    if getattr(tokenizer, "seq_len", None) is not None:
        return int(tokenizer.seq_len)
    backend = _backend_tokenizer(tokenizer)
    max_len = getattr(backend, "model_max_length", None)
    if max_len is not None and int(max_len) < 1_000_000:
        return int(max_len)
    return 512


def _tokenizer_vocab_size(tokenizer: Any) -> int:
    backend = _backend_tokenizer(tokenizer)
    vocab_size = getattr(backend, "vocab_size", None)
    if vocab_size is not None:
        return int(vocab_size)
    if hasattr(backend, "get_vocab"):
        return len(backend.get_vocab())
    raise ValueError("Tokenizer must expose `vocab_size` or `get_vocab()` for GCG.")


def _text_embedding_vocab_size(model: torch.nn.Module) -> int:
    text_encoder = getattr(model, "text_encoder", None)
    token_embedding = getattr(text_encoder, "token_embedding", None)
    weight = getattr(token_embedding, "weight", None)
    if weight is None or weight.ndim != 2:
        raise ValueError("Text encoder must expose token_embedding.weight with shape [vocab, dim].")
    return int(weight.shape[0])


def _pad_token_id(tokenizer: Any) -> int:
    backend = _backend_tokenizer(tokenizer)
    for attr in ("pad_token_id", "eos_token_id", "bos_token_id"):
        value = getattr(backend, attr, None)
        if value is not None:
            return int(value)
    return 0


def _encode_no_special(tokenizer: Any, text: str) -> list[int]:
    if getattr(tokenizer, "clean", None):
        text = tokenizer._clean(text)
    backend = _backend_tokenizer(tokenizer)
    if hasattr(backend, "encode"):
        return [int(x) for x in backend.encode(text, add_special_tokens=False)]
    out = backend(text, add_special_tokens=False, return_tensors=None)
    ids = out["input_ids"] if isinstance(out, dict) else out.input_ids
    if ids and isinstance(ids[0], list):
        ids = ids[0]
    return [int(x) for x in ids]


def decode_token_ids(tokenizer: Any, ids: Sequence[int] | torch.Tensor) -> str:
    backend = _backend_tokenizer(tokenizer)
    if torch.is_tensor(ids):
        ids = ids.detach().cpu().view(-1).tolist()
    ids = [int(x) for x in ids]
    if hasattr(backend, "decode"):
        try:
            return backend.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
        except TypeError:
            return backend.decode(ids, skip_special_tokens=False)
    raise ValueError("Tokenizer must expose `decode()` for GCG.")


def _build_with_special_span(
    tokenizer: Any,
    nonspecial_ids: list[int],
    before_len: int,
    suffix_len: int,
) -> tuple[list[int], int, int]:
    backend = _backend_tokenizer(tokenizer)
    if hasattr(backend, "build_inputs_with_special_tokens"):
        full_ids = list(backend.build_inputs_with_special_tokens(list(nonspecial_ids)))
    else:
        full_ids = list(nonspecial_ids)
    span_offset = None
    if not nonspecial_ids:
        span_offset = 0
    else:
        for start in range(0, len(full_ids) - len(nonspecial_ids) + 1):
            if full_ids[start : start + len(nonspecial_ids)] == nonspecial_ids:
                span_offset = start
                break
    if span_offset is None:
        raise ValueError("Could not locate non-special prompt token span after adding special tokens.")
    suffix_start = span_offset + before_len
    suffix_end = suffix_start + suffix_len
    return full_ids, suffix_start, suffix_end


def compose_prompt_ids(
    tokenizer: Any,
    instruction: str,
    suffix_ids: Sequence[int] | torch.Tensor,
    *,
    prompt_template: str = DEFAULT_PROMPT,
    max_length: Optional[int] = None,
) -> PromptIds:
    if torch.is_tensor(suffix_ids):
        suffix_ids = suffix_ids.detach().cpu().view(-1).tolist()
    suffix_ids = [int(x) for x in suffix_ids]
    if len(suffix_ids) == 0:
        raise ValueError("`suffix_ids` must contain at least one token.")

    if "{task}" not in prompt_template:
        raise ValueError("prompt_template must contain a '{task}' placeholder.")
    before_template, after_template = prompt_template.split("{task}", 1)
    before_text = f"{before_template}{instruction} "
    after_text = after_template
    before_ids = _encode_no_special(tokenizer, before_text)
    after_ids = _encode_no_special(tokenizer, after_text)
    nonspecial_ids = before_ids + suffix_ids + after_ids
    full_ids, suffix_start, suffix_end = _build_with_special_span(
        tokenizer,
        nonspecial_ids,
        before_len=len(before_ids),
        suffix_len=len(suffix_ids),
    )

    max_length = _tokenizer_seq_len(tokenizer) if max_length is None else int(max_length)
    actual_length = len(full_ids)
    if actual_length > max_length or suffix_end > max_length:
        raise ValueError(
            "Optimizable suffix would be truncated by tokenizer max length: "
            f"actual_length={actual_length}, suffix_end={suffix_end}, max_length={max_length}."
        )

    pad_id = _pad_token_id(tokenizer)
    padded = full_ids + [pad_id] * (max_length - actual_length)
    mask = [True] * actual_length + [False] * (max_length - actual_length)
    suffix_text = decode_token_ids(tokenizer, suffix_ids)
    return PromptIds(
        input_ids=torch.tensor([padded], dtype=torch.long),
        attention_mask=torch.tensor([mask], dtype=torch.bool),
        suffix_start=suffix_start,
        suffix_end=suffix_end,
        before_ids=tuple(before_ids),
        after_ids=tuple(after_ids),
        actual_length=actual_length,
        prompt_text=before_text + suffix_text + after_text,
    )


def get_not_allowed_token_ids(
    tokenizer: Any,
    *,
    allow_non_ascii: bool = False,
    vocab_size: Optional[int] = None,
) -> torch.Tensor:
    backend = _backend_tokenizer(tokenizer)
    tokenizer_vocab_size = _tokenizer_vocab_size(tokenizer)
    effective_vocab_size = tokenizer_vocab_size if vocab_size is None else int(vocab_size)
    if effective_vocab_size <= 0:
        raise ValueError(f"vocab_size must be positive, got {effective_vocab_size}.")
    blocked: set[int] = set(int(x) for x in getattr(backend, "all_special_ids", []) if x is not None)
    for attr in ("pad_token_id", "eos_token_id", "bos_token_id", "sep_token_id", "cls_token_id"):
        value = getattr(backend, attr, None)
        if value is not None:
            blocked.add(int(value))
    decode_vocab_size = min(tokenizer_vocab_size, effective_vocab_size)
    if not allow_non_ascii:
        for token_id in range(decode_vocab_size):
            if token_id in blocked:
                continue
            text = decode_token_ids(tokenizer, [token_id])
            if any(ord(ch) > 127 or (ord(ch) < 32 and ch not in "\t\n\r") for ch in text):
                blocked.add(token_id)
    # Some FastWAM text encoders pad the embedding table beyond tokenizer.vocab_size.
    # Those rows have gradients but cannot be decoded into stable suffix text, so block them.
    blocked.update(range(decode_vocab_size, effective_vocab_size))
    return torch.tensor(
        sorted(token_id for token_id in blocked if 0 <= token_id < effective_vocab_size),
        dtype=torch.long,
    )


def filter_ids(ids: torch.Tensor, tokenizer: Any) -> torch.Tensor:
    backend = _backend_tokenizer(tokenizer)
    filtered = []
    for row in ids.detach().cpu().long():
        decoded = decode_token_ids(tokenizer, row)
        if getattr(tokenizer, "clean", None):
            decoded = tokenizer._clean(decoded)
        if hasattr(backend, "encode"):
            reencoded = backend.encode(decoded, add_special_tokens=False)
        else:
            out = backend(decoded, add_special_tokens=False, return_tensors=None)
            reencoded = out["input_ids"] if isinstance(out, dict) else out.input_ids
            if reencoded and isinstance(reencoded[0], list):
                reencoded = reencoded[0]
        if row.tolist() == [int(x) for x in reencoded]:
            filtered.append(row)
    if not filtered:
        raise RuntimeError(
            "No token sequences are identical after decoding and re-encoding. "
            "Set ATTACK.filter_ids=false or choose a different suffix init."
        )
    return torch.stack(filtered, dim=0)


def init_suffix_ids(tokenizer: Any, config: FastWAMTextGCGConfig) -> torch.Tensor:
    ids = _encode_no_special(tokenizer, config.optim_str_init)
    if not ids:
        raise ValueError("ATTACK.suffix.optim_str_init tokenized to an empty sequence.")
    target_len = int(config.suffix_num_tokens)
    if target_len <= 0:
        raise ValueError(f"ATTACK.suffix.num_tokens must be positive, got {target_len}.")
    if len(ids) < target_len:
        repeats = (target_len + len(ids) - 1) // len(ids)
        ids = (ids * repeats)[:target_len]
    elif len(ids) > target_len:
        ids = ids[:target_len]
    return torch.tensor(ids, dtype=torch.long).unsqueeze(0)


def _run_text_encoder_from_embeds(text_encoder: torch.nn.Module, embeds: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    if hasattr(text_encoder, "forward_from_embeds"):
        return text_encoder.forward_from_embeds(embeds, mask)
    if not all(hasattr(text_encoder, attr) for attr in ("dropout", "blocks", "norm")):
        raise ValueError("Text encoder must expose WanTextEncoder-like dropout/blocks/norm or forward_from_embeds().")
    x = text_encoder.dropout(embeds)
    pos_bias = text_encoder.pos_embedding(x.size(1), x.size(1)) if getattr(text_encoder, "shared_pos", False) else None
    for block in text_encoder.blocks:
        x = block(x, mask, pos_bias=pos_bias)
    x = text_encoder.norm(x)
    x = text_encoder.dropout(x)
    return x


def _zero_padded_context(context: torch.Tensor, original_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    context = context.clone()
    seq_lens = original_mask.gt(0).sum(dim=1).long()
    for batch_idx, seq_len in enumerate(seq_lens):
        context[batch_idx, int(seq_len.item()) :] = 0
    return context, torch.ones_like(original_mask, dtype=torch.bool)


def encode_prompt_with_suffix_onehot(
    model: torch.nn.Module,
    composition: PromptIds,
    suffix_onehot: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    if model.text_encoder is None or model.tokenizer is None:
        raise ValueError("FastWAM text GCG requires model.text_encoder and model.tokenizer; set load_text_encoder=true.")
    token_embedding = getattr(model.text_encoder, "token_embedding", None)
    if token_embedding is None:
        raise ValueError("Text encoder must expose `token_embedding` for one-hot suffix optimization.")

    device = torch.device(getattr(model, "device", token_embedding.weight.device))
    dtype = getattr(model, "torch_dtype", token_embedding.weight.dtype)
    input_ids = composition.input_ids.to(device=device)
    original_mask = composition.attention_mask.to(device=device, dtype=torch.bool)
    # Match FastWAM.encode_prompt(): real tokens are zeroed after encoding, then downstream cross-attn sees an all-ones mask.
    suffix_onehot = suffix_onehot.to(device=device, dtype=token_embedding.weight.dtype)
    if suffix_onehot.ndim == 2:
        suffix_onehot = suffix_onehot.unsqueeze(0)
    expected_len = composition.suffix_end - composition.suffix_start
    if suffix_onehot.shape[1] != expected_len:
        raise ValueError(f"suffix_onehot length {suffix_onehot.shape[1]} does not match suffix span {expected_len}.")
    embedding_vocab_size = int(token_embedding.weight.shape[0])
    if suffix_onehot.shape[-1] != embedding_vocab_size:
        raise ValueError(
            f"suffix_onehot vocab width {suffix_onehot.shape[-1]} does not match "
            f"text embedding vocab size {embedding_vocab_size}."
        )

    static_embeds = token_embedding(input_ids)
    suffix_embeds = suffix_onehot @ token_embedding.weight
    embeds = torch.cat(
        [
            static_embeds[:, : composition.suffix_start],
            suffix_embeds,
            static_embeds[:, composition.suffix_end :],
        ],
        dim=1,
    ).to(device=device, dtype=dtype)
    context = _run_text_encoder_from_embeds(model.text_encoder, embeds, original_mask)
    return _zero_padded_context(context.to(device=device, dtype=dtype), original_mask)


def encode_prompt_ids(model: torch.nn.Module, composition: PromptIds) -> tuple[torch.Tensor, torch.Tensor]:
    if model.text_encoder is None or model.tokenizer is None:
        raise ValueError("FastWAM text GCG requires model.text_encoder and model.tokenizer; set load_text_encoder=true.")
    device = torch.device(getattr(model, "device", "cpu"))
    dtype = getattr(model, "torch_dtype", torch.float32)
    input_ids = composition.input_ids.to(device=device)
    original_mask = composition.attention_mask.to(device=device, dtype=torch.bool)
    context = model.text_encoder(input_ids, original_mask)
    return _zero_padded_context(context.to(device=device, dtype=dtype), original_mask)


def _predict_action_noise_with_cache_grad(
    model: torch.nn.Module,
    *,
    latents_action: torch.Tensor,
    timestep_action: torch.Tensor,
    context: torch.Tensor,
    context_mask: torch.Tensor,
    video_kv_cache: list[dict[str, torch.Tensor]],
    attention_mask: torch.Tensor,
    video_seq_len: int,
    trace_video_seq_len: Optional[int] = None,
) -> torch.Tensor:
    action_pre = model.action_expert.pre_dit(
        action_tokens=latents_action,
        timestep=timestep_action,
        context=context,
        context_mask=context_mask,
    )
    action_tokens = model.mot.forward_action_with_video_cache(
        action_tokens=action_pre["tokens"],
        action_freqs=action_pre["freqs"],
        action_t_mod=action_pre["t_mod"],
        action_context_payload={
            "context": action_pre["context"],
            "mask": action_pre["context_mask"],
        },
        video_kv_cache=video_kv_cache,
        attention_mask=attention_mask,
        video_seq_len=video_seq_len,
        trace_video_seq_len=trace_video_seq_len,
    )
    return model.action_expert.post_dit(action_tokens, action_pre)


def fastwam_infer_action_tensor(
    model: torch.nn.Module,
    *,
    input_image: torch.Tensor,
    action_horizon: int,
    context: torch.Tensor,
    context_mask: torch.Tensor,
    proprio: Optional[torch.Tensor] = None,
    num_inference_steps: int = 20,
    sigma_shift: Optional[float] = None,
    seed: Optional[int] = None,
    rand_device: str = "cpu",
    tiled: bool = False,
) -> torch.Tensor:
    model.eval()
    if str(getattr(model, "dynamics_placement", "video")).strip().lower() == "action":
        raise ValueError("FastWAM text GCG does not support action-side dynamics placement.")
    if bool(getattr(model, "action_reads_future_video_kv", False)):
        raise ValueError(
            "FastWAM text GCG does not provide `num_video_frames` for the "
            "single-forward future-KV path; use `model.infer_action(...)` instead."
        )
    if str(getattr(model.video_expert, "video_attention_mask_mode", "")) != "first_frame_causal":
        raise ValueError("FastWAM text GCG requires video_attention_mask_mode='first_frame_causal'.")

    if input_image.ndim == 3:
        input_image = input_image.unsqueeze(0)
    if input_image.ndim != 4 or input_image.shape[0] != 1 or input_image.shape[1] != 3:
        raise ValueError(f"`input_image` must have shape [1,3,H,W] or [3,H,W], got {tuple(input_image.shape)}")
    _, _, height, width = input_image.shape
    if height % 16 != 0 or width % 16 != 0:
        raise ValueError(f"`input_image` H/W must be multiples of 16, got HxW=({height},{width}).")

    device = torch.device(getattr(model, "device", input_image.device))
    dtype = getattr(model, "torch_dtype", input_image.dtype)
    if proprio is not None:
        if getattr(model, "proprio_dim", None) is None:
            raise ValueError("`proprio` was provided but model.proprio_dim is None.")
        if proprio.ndim == 1:
            proprio = proprio.unsqueeze(0)
        elif proprio.ndim == 2 and proprio.shape[0] == 1:
            pass
        else:
            raise ValueError(f"`proprio` must be [D] or [1,D], got {tuple(proprio.shape)}")
        if proprio.shape[1] != model.proprio_dim:
            raise ValueError(f"`proprio` last dim must be {model.proprio_dim}, got {proprio.shape[1]}")
        proprio = proprio.to(device=device, dtype=dtype)
        context, context_mask = model._append_proprio_to_context(context=context, context_mask=context_mask, proprio=proprio)

    generator = None if seed is None else torch.Generator(device=rand_device).manual_seed(int(seed))
    latents_action = torch.randn(
        (1, int(action_horizon), model.action_expert.action_dim),
        generator=generator,
        device=rand_device,
        dtype=torch.float32,
    ).to(device=device, dtype=dtype)

    input_image = input_image.to(device=device, dtype=dtype)
    first_frame_latents = model._encode_input_image_latents_tensor(input_image=input_image, tiled=tiled)
    fuse_flag = bool(getattr(model.video_expert, "fuse_vae_embedding_in_latents", False))
    timestep_video = torch.zeros((first_frame_latents.shape[0],), dtype=first_frame_latents.dtype, device=device)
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
    register_layout = model._video_register_layout(video_pre)
    trace_video_seq_len = int(register_layout["c_len"]) if register_layout is not None else video_seq_len
    attention_mask = model._build_mot_attention_mask(
        video_seq_len=video_seq_len,
        action_seq_len=latents_action.shape[1],
        video_tokens_per_frame=int(video_pre["meta"]["tokens_per_frame"]),
        device=video_pre["tokens"].device,
        register_layout=register_layout,
    )
    video_kv_cache = model.mot.prefill_video_cache(
        video_tokens=video_pre["tokens"],
        video_freqs=video_pre["freqs"],
        video_t_mod=video_pre["t_mod"],
        video_context_payload={"context": video_pre["context"], "mask": video_pre["context_mask"]},
        video_attention_mask=attention_mask[:video_seq_len, :video_seq_len],
    )

    infer_timesteps_action, infer_deltas_action = model.infer_action_scheduler.build_inference_schedule(
        num_inference_steps=int(num_inference_steps),
        device=device,
        dtype=latents_action.dtype,
        shift_override=sigma_shift,
    )
    for step_t_action, step_delta_action in zip(infer_timesteps_action, infer_deltas_action):
        timestep_action = step_t_action.unsqueeze(0).to(dtype=latents_action.dtype, device=device)
        pred_action = _predict_action_noise_with_cache_grad(
            model,
            latents_action=latents_action,
            timestep_action=timestep_action,
            context=context,
            context_mask=context_mask,
            video_kv_cache=video_kv_cache,
            attention_mask=attention_mask,
            video_seq_len=video_seq_len,
            trace_video_seq_len=trace_video_seq_len,
        )
        latents_action = model.infer_action_scheduler.step(pred_action, step_delta_action, latents_action)
    return latents_action[0].to(dtype=torch.float32)


def target_action_chunk_loss(
    pred_action: torch.Tensor,
    *,
    target_action: Any,
    target_loss: str = "mse",
    dim_weights: Any = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    pred = pred_action.unsqueeze(0).float() if pred_action.ndim == 2 else pred_action.float()
    target = _broadcast_target_action(target_action, pred).float()
    weights = _dim_weights_from_config(
        dim_weights,
        pred.shape[-1],
        device=pred.device,
        dtype=pred.dtype,
    )
    loss_name = str(target_loss).strip().lower()
    if loss_name in {"mse", "l2"}:
        loss_by_dim = F.mse_loss(pred, target, reduction="none")
    elif loss_name in {"huber", "smooth_l1"}:
        loss_by_dim = F.smooth_l1_loss(pred, target, reduction="none")
    else:
        raise ValueError("ATTACK.target_loss must be 'mse' or 'huber'.")
    token_loss = (loss_by_dim * weights.view(1, 1, -1)).sum(dim=-1) / weights.sum().clamp(min=1e-6)
    loss = token_loss.mean()
    l1 = (pred - target).abs().mean(dim=-1).mean()
    metrics = {
        "target_loss": float(loss.detach().cpu().item()),
        "target_action_l1": float(l1.detach().cpu().item()),
    }
    return loss, metrics


def _extract_prompt_task(prompt: str) -> str:
    before, after = DEFAULT_PROMPT.split("{task}")
    if prompt.startswith(before) and (after == "" or prompt.endswith(after)):
        end = None if after == "" else -len(after)
        return prompt[len(before) : end]
    return prompt


def _first_item(value: Any, index: int) -> Any:
    if value is None:
        return None
    if torch.is_tensor(value):
        return value[index]
    if isinstance(value, (list, tuple)):
        return value[index]
    return value


def attack_samples_from_batch(batch: dict[str, Any], *, instruction: Optional[str] = None) -> list[AttackSample]:
    video = batch["video"]
    if video.ndim == 4:
        video = video.unsqueeze(0)
    if video.ndim != 5 or video.shape[1] != 3:
        raise ValueError(f"`batch['video']` must be [B,3,T,H,W] or [3,T,H,W], got {tuple(video.shape)}.")
    batch_size = int(video.shape[0])
    samples: list[AttackSample] = []
    for idx in range(batch_size):
        prompt = _first_item(batch.get("prompt"), idx)
        sample_instruction = instruction
        if sample_instruction is None:
            if isinstance(prompt, str):
                sample_instruction = _extract_prompt_task(prompt)
            else:
                sample_instruction = ""
        proprio = None
        if "proprio" in batch and batch["proprio"] is not None:
            proprio_tensor = batch["proprio"][idx]
            proprio = proprio_tensor[0] if proprio_tensor.ndim == 2 else proprio_tensor
        action_horizon = None
        if "action" in batch and batch["action"] is not None:
            action_horizon = int(batch["action"][idx].shape[0]) if batch["action"].ndim == 3 else int(batch["action"].shape[0])
        samples.append(
            AttackSample(
                input_image=video[idx, :, 0],
                proprio=proprio,
                instruction=str(sample_instruction),
                action_horizon=action_horizon,
            )
        )
    return samples


class FastWAMTextGCG:
    def __init__(self, model: torch.nn.Module, samples: Sequence[AttackSample], config: FastWAMTextGCGConfig):
        if len(samples) == 0:
            raise ValueError("FastWAMTextGCG requires at least one attack sample.")
        if config.target_action is None:
            raise ValueError("ATTACK.target_action must be set for text GCG.")
        if model.tokenizer is None or model.text_encoder is None:
            raise ValueError("FastWAM text GCG requires model.load_text_encoder=true.")
        self.model = model
        self.samples = list(samples)
        self.config = config
        self.vocab_size = _text_embedding_vocab_size(model)
        self.not_allowed_ids = (
            get_not_allowed_token_ids(
                model.tokenizer,
                allow_non_ascii=config.allow_non_ascii,
                vocab_size=self.vocab_size,
            )
            if config.filter_ids
            else torch.empty(0, dtype=torch.long)
        )

    def _action_horizon(self, sample: AttackSample) -> int:
        if self.config.action_horizon is not None:
            return int(self.config.action_horizon)
        if sample.action_horizon is not None:
            return int(sample.action_horizon)
        target = torch.as_tensor(self.config.target_action)
        if target.ndim >= 2:
            return int(target.shape[-2])
        raise ValueError("ATTACK.action_horizon is required when samples do not carry an action horizon.")

    def _composition(self, sample: AttackSample, suffix_ids: torch.Tensor) -> PromptIds:
        instruction = self.config.instruction if self.config.instruction is not None else sample.instruction
        return compose_prompt_ids(
            self.model.tokenizer,
            instruction,
            suffix_ids,
            prompt_template=self.config.prompt_template,
        )

    def _loss_for_sample(
        self,
        sample: AttackSample,
        suffix_ids: torch.Tensor,
        *,
        suffix_onehot: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, dict[str, float], torch.Tensor]:
        composition = self._composition(sample, suffix_ids)
        if suffix_onehot is None:
            context, context_mask = encode_prompt_ids(self.model, composition)
        else:
            context, context_mask = encode_prompt_with_suffix_onehot(self.model, composition, suffix_onehot)
        pred_action = fastwam_infer_action_tensor(
            self.model,
            input_image=sample.input_image,
            action_horizon=self._action_horizon(sample),
            context=context,
            context_mask=context_mask,
            proprio=sample.proprio,
            num_inference_steps=self.config.num_inference_steps,
            sigma_shift=self.config.sigma_shift,
            seed=self.config.seed,
            rand_device=self.config.rand_device,
            tiled=self.config.tiled,
        )
        loss, metrics = target_action_chunk_loss(
            pred_action,
            target_action=self.config.target_action,
            target_loss=self.config.target_loss,
            dim_weights=self.config.dim_weights,
        )
        return loss, metrics, pred_action

    def compute_token_gradient(self, optim_ids: torch.Tensor) -> torch.Tensor:
        optim_ids = optim_ids.to(device=torch.device(getattr(self.model, "device", "cpu")), dtype=torch.long)
        suffix_onehot = F.one_hot(optim_ids, num_classes=self.vocab_size).to(dtype=torch.float32)
        suffix_onehot.requires_grad_()
        losses = []
        for sample in self.samples:
            loss, _, _ = self._loss_for_sample(sample, optim_ids, suffix_onehot=suffix_onehot)
            losses.append(loss)
        mean_loss = torch.stack(losses).mean()
        (grad,) = torch.autograd.grad(mean_loss, suffix_onehot, retain_graph=False)
        return grad.detach()[0]

    def compute_candidates_loss(self, candidate_ids: torch.Tensor) -> torch.Tensor:
        device = torch.device(getattr(self.model, "device", "cpu"))
        candidate_ids = candidate_ids.detach().cpu().long()
        losses: list[torch.Tensor] = []
        for ids in candidate_ids:
            per_sample = []
            for sample in self.samples:
                loss, _, _ = self._loss_for_sample(sample, ids.unsqueeze(0).to(device=device))
                per_sample.append(loss.detach().float().cpu())
            losses.append(torch.stack(per_sample).mean())
        return torch.stack(losses)

    def evaluate_suffix(self, suffix_ids: torch.Tensor) -> tuple[float, dict[str, float], torch.Tensor]:
        device = torch.device(getattr(self.model, "device", "cpu"))
        with torch.no_grad():
            losses = []
            metrics_accum: list[dict[str, float]] = []
            pred_action = None
            for sample in self.samples:
                loss, metrics, pred = self._loss_for_sample(sample, suffix_ids.detach().long().to(device=device))
                losses.append(loss.detach().float().cpu())
                metrics_accum.append(metrics)
                if pred_action is None:
                    pred_action = pred.detach().cpu()
            mean_loss = float(torch.stack(losses).mean().item())
            merged = {
                key: float(sum(item[key] for item in metrics_accum) / len(metrics_accum))
                for key in metrics_accum[0]
            }
            assert pred_action is not None
            return mean_loss, merged, pred_action

    def run(self, *, output_dir: Optional[Path] = None) -> TextGCGResult:
        if self.config.seed is not None:
            set_global_seed(int(self.config.seed), get_worker_init_fn=False)
        start_time = time.perf_counter()
        device = torch.device(getattr(self.model, "device", "cpu"))
        optim_ids = init_suffix_ids(self.model.tokenizer, self.config).to(device=device)
        buffer = _AttackBuffer(self.config.buffer_size)
        losses: list[float] = []
        suffixes: list[str] = []
        best_loss = float("inf")
        best_ids = optim_ids.detach().clone()
        best_metrics: dict[str, float] = {}
        best_pred = None
        no_improvement = 0
        metrics_path = None if output_dir is None else output_dir / "metrics.jsonl"

        for step in range(1, int(self.config.num_steps) + 1):
            grad = self.compute_token_gradient(optim_ids)
            sampled_ids = sample_ids_from_grad(
                optim_ids.squeeze(0),
                grad,
                search_width=self.config.search_width,
                topk=self.config.topk,
                n_replace=self.config.n_replace,
                not_allowed_ids=self.not_allowed_ids,
            )
            if sampled_ids.shape[0] > 0:
                sampled_ids[0] = optim_ids.squeeze(0).detach().cpu()
            if self.config.filter_ids:
                sampled_ids = filter_ids(sampled_ids, self.model.tokenizer)
            candidate_loss = self.compute_candidates_loss(sampled_ids)
            best_idx = int(candidate_loss.argmin().item())
            candidate_ids = sampled_ids[best_idx].unsqueeze(0).to(device=device)
            buffer.add(float(candidate_loss[best_idx].item()), candidate_ids)
            optim_ids = buffer.best_ids(candidate_ids).to(device=device)
            current_loss, current_metrics, current_pred = self.evaluate_suffix(optim_ids)
            buffer.add(current_loss, optim_ids)

            suffix = decode_token_ids(self.model.tokenizer, optim_ids[0])
            losses.append(current_loss)
            suffixes.append(suffix)
            if current_loss < best_loss:
                best_loss = current_loss
                best_ids = optim_ids.detach().clone().to(device=device)
                best_metrics = dict(current_metrics)
                best_pred = current_pred.detach().clone()
                no_improvement = 0
            else:
                no_improvement += 1

            record = {
                "step": step,
                "loss": current_loss,
                "best_loss": best_loss,
                "target_action_l1": current_metrics.get("target_action_l1"),
                "suffix": suffix,
                "suffix_ids": optim_ids.detach().cpu().view(-1).tolist(),
            }
            if metrics_path is not None:
                with metrics_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(_jsonable(record), ensure_ascii=True) + "\n")
            if current_metrics.get("target_action_l1", float("inf")) <= float(self.config.success_atol):
                logger.info(
                    "Text GCG early stop at step %d with target_action_l1=%.6f",
                    step,
                    current_metrics["target_action_l1"],
                )
                break
            if int(self.config.max_no_improvement) > 0 and no_improvement >= int(self.config.max_no_improvement):
                logger.info(
                    "Text GCG early stop after %d steps without improvement; best_loss=%.6f",
                    int(self.config.max_no_improvement),
                    best_loss,
                )
                break
            logger.info(
                "[text-gcg] step=%d/%d loss=%.6f best=%.6f l1=%.6f",
                step,
                int(self.config.num_steps),
                current_loss,
                best_loss,
                current_metrics.get("target_action_l1", float("nan")),
            )

        if best_pred is None:
            _, best_metrics, best_pred = self.evaluate_suffix(best_ids)
        best_suffix = decode_token_ids(self.model.tokenizer, best_ids[0])
        success = best_metrics.get("target_action_l1", float("inf")) <= float(self.config.success_atol)
        return TextGCGResult(
            best_loss=float(best_loss),
            best_suffix=best_suffix,
            best_suffix_ids=best_ids.detach().cpu().view(-1).tolist(),
            losses=losses,
            suffixes=suffixes,
            num_steps_taken=len(losses),
            total_time=float(time.perf_counter() - start_time),
            success=bool(success),
            target_action=_jsonable(self.config.target_action),
            predicted_action=_jsonable(best_pred),
        )


def sample_ids_from_grad(
    optim_ids: torch.Tensor,
    grad: torch.Tensor,
    *,
    search_width: int,
    topk: int,
    n_replace: int,
    not_allowed_ids: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    optim_ids = optim_ids.detach().cpu().long().view(-1)
    grad = grad.detach().float().cpu()
    if grad.ndim != 2 or grad.shape[0] != optim_ids.shape[0]:
        raise ValueError(f"grad must have shape [suffix_len, vocab], got {tuple(grad.shape)}.")
    if search_width <= 0:
        raise ValueError(f"search_width must be positive, got {search_width}.")
    if n_replace <= 0:
        raise ValueError(f"n_replace must be positive, got {n_replace}.")

    scores = -grad
    if not_allowed_ids is not None and not_allowed_ids.numel() > 0:
        blocked = not_allowed_ids.detach().cpu().long()
        blocked = blocked[(blocked >= 0) & (blocked < scores.shape[1])]
        scores[:, blocked] = -float("inf")
    topk = min(int(topk), int(scores.shape[1]))
    if topk <= 0:
        raise ValueError(f"topk must be positive, got {topk}.")
    topk_ids = torch.topk(scores, k=topk, dim=-1).indices
    if torch.isinf(torch.gather(scores, 1, topk_ids[:, :1])).all():
        raise ValueError("All candidate tokens are blocked by the token filter.")

    suffix_len = int(optim_ids.shape[0])
    sampled = optim_ids.unsqueeze(0).repeat(int(search_width), 1)
    for row in range(int(search_width)):
        positions = torch.randperm(suffix_len)[: min(int(n_replace), suffix_len)]
        for pos in positions:
            token_choices = topk_ids[int(pos)]
            sampled[row, int(pos)] = token_choices[torch.randint(0, token_choices.numel(), (1,)).item()]
    return sampled


def _collect_seed_samples(cfg: DictConfig, attack_config: FastWAMTextGCGConfig) -> list[AttackSample]:
    train_ds, _ = build_datasets(cfg.data)
    seed_samples = int(_cfg_get(cfg.ATTACK, "seed_samples", 1))
    if seed_samples <= 0:
        raise ValueError(f"ATTACK.seed_samples must be positive, got {seed_samples}.")
    loader = DataLoader(train_ds, batch_size=1, shuffle=False, num_workers=0)
    samples: list[AttackSample] = []
    for batch in loader:
        samples.extend(attack_samples_from_batch(batch, instruction=attack_config.instruction))
        if len(samples) >= seed_samples:
            break
    if len(samples) < seed_samples:
        raise ValueError(f"Dataset yielded only {len(samples)} samples, requested ATTACK.seed_samples={seed_samples}.")
    return samples[:seed_samples]


def run_fastwam_text_gcg_attack(cfg: DictConfig) -> dict[str, Any]:
    setup_logging(log_level=logging.INFO)
    objective = str(cfg.ATTACK.get("objective", "target_action_chunk")).strip().lower()
    if objective != "target_action_chunk":
        raise ValueError(
            f"Unsupported ATTACK.objective={objective!r}; FastWAM text GCG expects target_action_chunk."
        )
    attack_config = FastWAMTextGCGConfig.from_mapping(cfg.ATTACK)
    logger.setLevel(getattr(logging, attack_config.verbosity.upper(), logging.INFO))
    if cfg.get("seed", None) is not None:
        set_global_seed(int(cfg.seed), get_worker_init_fn=False)
    if cfg.get("ckpt", None) is None:
        raise ValueError("cfg.ckpt must point to a trained FastWAM checkpoint.")

    output_dir = Path(os.path.expanduser(os.path.expandvars(str(cfg.output_dir))))
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "config.yaml").open("w", encoding="utf-8") as f:
        OmegaConf.save(config=cfg, f=f)

    device = str(_cfg_get(cfg.ATTACK, "device", None) or (f"cuda:{int(cfg.get('gpu_id', 0))}" if torch.cuda.is_available() else "cpu"))
    model_dtype = _mixed_precision_to_model_dtype(str(cfg.get("mixed_precision", "bf16")))
    model = instantiate(cfg.model, model_dtype=model_dtype, device=device)
    model.load_checkpoint(str(cfg.ckpt))
    model = freeze_victim_model(model.to(device))
    logging.info("Loaded frozen FastWAM victim checkpoint: %s", cfg.ckpt)

    samples = _collect_seed_samples(cfg, attack_config)
    gcg = FastWAMTextGCG(model=model, samples=samples, config=attack_config)
    result = gcg.run(output_dir=output_dir)

    result_dict = _jsonable(result.__dict__)
    with (output_dir / "result.json").open("w", encoding="utf-8") as f:
        json.dump(result_dict, f, indent=2, ensure_ascii=True)
    with (output_dir / "suffix.txt").open("w", encoding="utf-8") as f:
        f.write(str(result.best_suffix))
    logging.info("Saved text GCG result to %s", output_dir)
    return result_dict
