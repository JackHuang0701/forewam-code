from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint

from fastwam.utils.logging_config import get_logger

from .action_dit import ActionDiT
from .mot import MoT
from .schedulers.scheduler_continuous import WanContinuousFlowMatchScheduler

logger = get_logger(__name__)


class _FallbackDinov2PatchEmbeddings(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.projection = nn.Conv2d(
            int(config.num_channels),
            int(config.hidden_size),
            kernel_size=int(config.patch_size),
            stride=int(config.patch_size),
        )

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        embeddings = self.projection(pixel_values)
        embeddings = embeddings.flatten(2).transpose(1, 2)
        return embeddings


class _FallbackDinov2Embeddings(nn.Module):
    def __init__(self, config):
        super().__init__()
        hidden_size = int(config.hidden_size)
        image_size = int(getattr(config, "image_size", 518))
        patch_size = int(config.patch_size)
        num_patches = (image_size // patch_size) ** 2
        self.cls_token = nn.Parameter(torch.randn(1, 1, hidden_size))
        self.mask_token = nn.Parameter(torch.zeros(1, hidden_size))
        self.num_register_tokens = int(getattr(config, "num_register_tokens", 0) or 0)
        if self.num_register_tokens > 0:
            self.register_tokens = nn.Parameter(torch.zeros(1, self.num_register_tokens, hidden_size))
        self.patch_embeddings = _FallbackDinov2PatchEmbeddings(config)
        self.position_embeddings = nn.Parameter(torch.randn(1, num_patches + 1, hidden_size))
        self.dropout = nn.Dropout(float(getattr(config, "hidden_dropout_prob", 0.0)))
        self.config = config

    def interpolate_pos_encoding(self, embeddings: torch.Tensor, height: int, width: int) -> torch.Tensor:
        num_patches = int(embeddings.shape[1]) - 1
        num_positions = int(self.position_embeddings.shape[1]) - 1
        if num_patches == num_positions and height == width:
            return self.position_embeddings

        class_pos_embed = self.position_embeddings[:, :1]
        patch_pos_embed = self.position_embeddings[:, 1:]
        dim = int(embeddings.shape[-1])
        patch_size = int(self.config.patch_size)
        grid_h = height // patch_size
        grid_w = width // patch_size
        src_grid = int(num_positions**0.5)
        patch_pos_embed = patch_pos_embed.reshape(1, src_grid, src_grid, dim).permute(0, 3, 1, 2)
        target_dtype = patch_pos_embed.dtype
        patch_pos_embed = F.interpolate(
            patch_pos_embed.to(dtype=torch.float32),
            size=(grid_h, grid_w),
            mode="bicubic",
            align_corners=False,
            antialias=True,
        ).to(dtype=target_dtype)
        patch_pos_embed = patch_pos_embed.permute(0, 2, 3, 1).reshape(1, grid_h * grid_w, dim)
        return torch.cat((class_pos_embed, patch_pos_embed), dim=1)

    def forward(self, pixel_values: torch.Tensor, bool_masked_pos: Optional[torch.Tensor] = None) -> torch.Tensor:
        batch_size, _, height, width = pixel_values.shape
        target_dtype = self.patch_embeddings.projection.weight.dtype
        embeddings = self.patch_embeddings(pixel_values.to(dtype=target_dtype))
        if bool_masked_pos is not None:
            embeddings = torch.where(
                bool_masked_pos.unsqueeze(-1),
                self.mask_token.to(embeddings.dtype).unsqueeze(0),
                embeddings,
            )
        cls_tokens = self.cls_token.expand(batch_size, -1, -1)
        embeddings = torch.cat((cls_tokens, embeddings), dim=1)
        embeddings = embeddings + self.interpolate_pos_encoding(embeddings, height, width)
        if self.num_register_tokens > 0:
            embeddings = torch.cat(
                (
                    embeddings[:, :1],
                    self.register_tokens.expand(batch_size, -1, -1),
                    embeddings[:, 1:],
                ),
                dim=1,
            )
        return self.dropout(embeddings)


class _FallbackDinov2SelfAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        hidden_size = int(config.hidden_size)
        self.num_attention_heads = int(config.num_attention_heads)
        self.attention_head_size = hidden_size // self.num_attention_heads
        self.all_head_size = self.num_attention_heads * self.attention_head_size
        qkv_bias = bool(getattr(config, "qkv_bias", True))
        self.query = nn.Linear(hidden_size, self.all_head_size, bias=qkv_bias)
        self.key = nn.Linear(hidden_size, self.all_head_size, bias=qkv_bias)
        self.value = nn.Linear(hidden_size, self.all_head_size, bias=qkv_bias)
        self.dropout = nn.Dropout(float(getattr(config, "attention_probs_dropout_prob", 0.0)))

    def _transpose_for_scores(self, x: torch.Tensor) -> torch.Tensor:
        new_shape = x.size()[:-1] + (self.num_attention_heads, self.attention_head_size)
        x = x.view(new_shape)
        return x.permute(0, 2, 1, 3)

    def forward(self, hidden_states: torch.Tensor, head_mask=None, output_attentions: bool = False):
        query_layer = self._transpose_for_scores(self.query(hidden_states))
        key_layer = self._transpose_for_scores(self.key(hidden_states))
        value_layer = self._transpose_for_scores(self.value(hidden_states))
        attention_scores = torch.matmul(query_layer, key_layer.transpose(-1, -2))
        attention_scores = attention_scores / (float(self.attention_head_size) ** 0.5)
        attention_probs = F.softmax(attention_scores, dim=-1)
        attention_probs = self.dropout(attention_probs)
        if head_mask is not None:
            attention_probs = attention_probs * head_mask
        context_layer = torch.matmul(attention_probs, value_layer)
        context_layer = context_layer.permute(0, 2, 1, 3).contiguous()
        context_layer = context_layer.view(context_layer.size()[:-2] + (self.all_head_size,))
        return (context_layer, attention_probs) if output_attentions else (context_layer,)


class _FallbackDinov2SelfOutput(nn.Module):
    def __init__(self, config):
        super().__init__()
        hidden_size = int(config.hidden_size)
        self.dense = nn.Linear(hidden_size, hidden_size)
        self.dropout = nn.Dropout(float(getattr(config, "hidden_dropout_prob", 0.0)))

    def forward(self, hidden_states: torch.Tensor, input_tensor: torch.Tensor) -> torch.Tensor:
        del input_tensor
        return self.dropout(self.dense(hidden_states))


class _FallbackDinov2Attention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.attention = _FallbackDinov2SelfAttention(config)
        self.output = _FallbackDinov2SelfOutput(config)

    def forward(self, hidden_states: torch.Tensor, head_mask=None, output_attentions: bool = False):
        self_outputs = self.attention(hidden_states, head_mask, output_attentions)
        attention_output = self.output(self_outputs[0], hidden_states)
        return (attention_output,) + self_outputs[1:]


class _FallbackDinov2LayerScale(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.lambda1 = nn.Parameter(
            float(getattr(config, "layerscale_value", 1.0)) * torch.ones(int(config.hidden_size))
        )

    def forward(self, hidden_state: torch.Tensor) -> torch.Tensor:
        return hidden_state * self.lambda1


class _FallbackDinov2SwiGLUFFN(nn.Module):
    def __init__(self, config):
        super().__init__()
        hidden_size = int(config.hidden_size)
        hidden_features = int(hidden_size * float(getattr(config, "mlp_ratio", 4)))
        hidden_features = (int(hidden_features * 2 / 3) + 7) // 8 * 8
        self.weights_in = nn.Linear(hidden_size, 2 * hidden_features, bias=True)
        self.weights_out = nn.Linear(hidden_features, hidden_size, bias=True)

    def forward(self, hidden_state: torch.Tensor) -> torch.Tensor:
        hidden_state = self.weights_in(hidden_state)
        x1, x2 = hidden_state.chunk(2, dim=-1)
        return self.weights_out(F.silu(x1) * x2)


class _FallbackDinov2MLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        hidden_size = int(config.hidden_size)
        hidden_features = int(hidden_size * float(getattr(config, "mlp_ratio", 4)))
        self.fc1 = nn.Linear(hidden_size, hidden_features, bias=True)
        self.fc2 = nn.Linear(hidden_features, hidden_size, bias=True)

    def forward(self, hidden_state: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.gelu(self.fc1(hidden_state)))


class _FallbackDinov2Layer(nn.Module):
    def __init__(self, config):
        super().__init__()
        hidden_size = int(config.hidden_size)
        eps = float(getattr(config, "layer_norm_eps", 1e-6))
        self.norm1 = nn.LayerNorm(hidden_size, eps=eps)
        self.attention = _FallbackDinov2Attention(config)
        self.layer_scale1 = _FallbackDinov2LayerScale(config)
        self.drop_path = nn.Identity()
        self.norm2 = nn.LayerNorm(hidden_size, eps=eps)
        if bool(getattr(config, "use_swiglu_ffn", False)):
            self.mlp = _FallbackDinov2SwiGLUFFN(config)
        else:
            self.mlp = _FallbackDinov2MLP(config)
        self.layer_scale2 = _FallbackDinov2LayerScale(config)

    def forward(self, hidden_states: torch.Tensor, head_mask=None, output_attentions: bool = False):
        self_attention_outputs = self.attention(
            self.norm1(hidden_states),
            head_mask,
            output_attentions=output_attentions,
        )
        attention_output = self.layer_scale1(self_attention_outputs[0])
        hidden_states = self.drop_path(attention_output) + hidden_states
        layer_output = self.norm2(hidden_states)
        layer_output = self.mlp(layer_output)
        layer_output = self.layer_scale2(layer_output)
        layer_output = self.drop_path(layer_output) + hidden_states
        return (layer_output,) + self_attention_outputs[1:]


class _FallbackDinov2Encoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.layer = nn.ModuleList(
            [_FallbackDinov2Layer(config) for _ in range(int(config.num_hidden_layers))]
        )


class _FallbackDinov2Model(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.embeddings = _FallbackDinov2Embeddings(config)
        self.encoder = _FallbackDinov2Encoder(config)
        self.layernorm = nn.LayerNorm(
            int(config.hidden_size),
            eps=float(getattr(config, "layer_norm_eps", 1e-6)),
        )

    def forward(self, pixel_values: torch.Tensor, return_dict: bool = True, **kwargs):
        del kwargs
        hidden_states = self.embeddings(pixel_values)
        for block in self.encoder.layer:
            hidden_states = block(hidden_states, None, False)[0]
        hidden_states = self.layernorm(hidden_states)
        if not return_dict:
            return (hidden_states, hidden_states[:, 0])
        return SimpleNamespace(last_hidden_state=hidden_states, pooler_output=hidden_states[:, 0])


def _load_local_dinov2_config(model_id: str, state_dict: Optional[dict[str, torch.Tensor]] = None):
    model_path = Path(model_id)
    config_path = model_path / "config.json"
    if not config_path.is_file():
        raise FileNotFoundError(f"Cannot use fallback DINOv2 loader; missing config.json in {model_id}")
    data = json.loads(config_path.read_text())
    if "num_register_tokens" not in data and state_dict is not None and "embeddings.register_tokens" in state_dict:
        data["num_register_tokens"] = int(state_dict["embeddings.register_tokens"].shape[1])
    data.setdefault("num_register_tokens", 0)
    data.setdefault("num_channels", 3)
    data.setdefault("image_size", 518)
    data.setdefault("patch_size", 14)
    data.setdefault("mlp_ratio", 4)
    data.setdefault("use_swiglu_ffn", False)
    data.setdefault("layer_norm_eps", 1e-6)
    data.setdefault("hidden_dropout_prob", 0.0)
    data.setdefault("attention_probs_dropout_prob", 0.0)
    data.setdefault("layerscale_value", 1.0)
    data.setdefault("qkv_bias", True)
    return SimpleNamespace(**data)


def _load_local_dinov2_state_dict(model_id: str) -> dict[str, torch.Tensor]:
    model_path = Path(model_id)
    safetensors_path = model_path / "model.safetensors"
    if safetensors_path.is_file():
        from safetensors.torch import load_file

        return load_file(str(safetensors_path), device="cpu")
    bin_path = model_path / "pytorch_model.bin"
    if bin_path.is_file():
        return torch.load(str(bin_path), map_location="cpu")
    raise FileNotFoundError(
        f"Cannot find DINOv2 weights in {model_id}; expected model.safetensors or pytorch_model.bin."
    )


def load_dinov2_model_compat(
    model_id: str,
    torch_dtype: torch.dtype,
    device: str = "cuda",
    load_pretrained: bool = True,
    attn_implementation: Optional[str] = None,
) -> nn.Module:
    """Load DINOv2 through Transformers, falling back to a local minimal implementation."""
    try:
        from transformers import AutoConfig, AutoModel

        kwargs = {"torch_dtype": torch_dtype, "trust_remote_code": False}
        if attn_implementation not in (None, "", "null"):
            kwargs["attn_implementation"] = str(attn_implementation)
        if load_pretrained:
            try:
                model = AutoModel.from_pretrained(model_id, **kwargs)
            except TypeError:
                kwargs.pop("attn_implementation", None)
                model = AutoModel.from_pretrained(model_id, **kwargs)
        else:
            config = AutoConfig.from_pretrained(model_id, trust_remote_code=False)
            model = AutoModel.from_config(config)
        return model.to(device=device, dtype=torch_dtype)
    except Exception as exc:
        if not Path(model_id).is_dir():
            raise
        logger.warning(
            "Falling back to local minimal DINOv2 loader for %s because Transformers could not load it: %s",
            model_id,
            repr(exc),
        )

    state_dict = _load_local_dinov2_state_dict(model_id) if load_pretrained else None
    config = _load_local_dinov2_config(model_id, state_dict=state_dict)
    model = _FallbackDinov2Model(config)
    if state_dict is not None:
        incompatible = model.load_state_dict(state_dict, strict=False)
        if incompatible.missing_keys or incompatible.unexpected_keys:
            raise ValueError(
                "Fallback DINOv2 state_dict mismatch: "
                f"missing={incompatible.missing_keys[:10]}, "
                f"unexpected={incompatible.unexpected_keys[:10]}"
            )
    return model.to(device=device, dtype=torch_dtype)


class Dinov2WithRegistersVisionAdapter(nn.Module):
    """Trainable DINOv2 visual K/V provider for ActionDiT."""

    IMAGENET_MEAN = (0.485, 0.456, 0.406)
    IMAGENET_STD = (0.229, 0.224, 0.225)

    def __init__(
        self,
        model_id: str = "facebook/dinov2-with-registers-giant",
        device: str = "cuda",
        torch_dtype: torch.dtype = torch.bfloat16,
        load_pretrained: bool = True,
        attn_implementation: Optional[str] = None,
        use_gradient_checkpointing: bool = False,
    ):
        super().__init__()
        self.model_id = str(model_id)
        self.use_gradient_checkpointing = bool(use_gradient_checkpointing)

        self.model = self._load_model(
            model_id=self.model_id,
            torch_dtype=torch_dtype,
            load_pretrained=bool(load_pretrained),
            attn_implementation=attn_implementation,
        )
        self.model = self._unwrap_base_model(self.model)
        self.model.to(device=device, dtype=torch_dtype)

        config = self.model.config
        self.hidden_dim = int(config.hidden_size)
        self.num_heads = int(config.num_attention_heads)
        self.attn_head_dim = self.hidden_dim // self.num_heads
        self.num_layers = int(config.num_hidden_layers)
        self.num_register_tokens = int(getattr(config, "num_register_tokens", 0))
        self.patch_size = int(getattr(config, "patch_size", 14))
        if self.hidden_dim % self.num_heads != 0:
            raise ValueError(
                f"DINO hidden_size={self.hidden_dim} is not divisible by num_heads={self.num_heads}."
            )
        if self.num_register_tokens <= 0:
            logger.warning(
                "DINOv2 source %s has no native register tokens; visual sequence will be CLS + patch tokens.",
                self.model_id,
            )

        self.register_buffer(
            "_image_mean",
            torch.tensor(self.IMAGENET_MEAN, dtype=torch.float32).view(1, 3, 1, 1),
            persistent=False,
        )
        self.register_buffer(
            "_image_std",
            torch.tensor(self.IMAGENET_STD, dtype=torch.float32).view(1, 3, 1, 1),
            persistent=False,
        )
        self.to(device=device, dtype=torch_dtype)

        if self.use_gradient_checkpointing and hasattr(self.model, "gradient_checkpointing_enable"):
            self.model.gradient_checkpointing_enable()

        logger.info(
            "Loaded DINOv2 visual KV provider %s: hidden=%d layers=%d heads=%d head_dim=%d register_tokens=%d patch=%d",
            self.model_id,
            self.hidden_dim,
            self.num_layers,
            self.num_heads,
            self.attn_head_dim,
            self.num_register_tokens,
            self.patch_size,
        )

    @staticmethod
    def _load_model(
        model_id: str,
        torch_dtype: torch.dtype,
        load_pretrained: bool,
        attn_implementation: Optional[str],
    ):
        return load_dinov2_model_compat(
            model_id=model_id,
            torch_dtype=torch_dtype,
            load_pretrained=load_pretrained,
            attn_implementation=attn_implementation,
        )

    @staticmethod
    def _unwrap_base_model(model: nn.Module) -> nn.Module:
        if hasattr(model, "embeddings") and hasattr(model, "encoder"):
            return model
        for attr in ("dinov2_with_registers", "dinov2"):
            base = getattr(model, attr, None)
            if base is not None and hasattr(base, "embeddings") and hasattr(base, "encoder"):
                return base
        raise TypeError(
            "Expected a DINOv2 base model with `.embeddings` and `.encoder`, "
            f"got {type(model).__name__}."
        )

    @property
    def blocks(self):
        return self.model.encoder.layer

    def expected_sequence_length(self, height: int, width: int) -> int:
        if height % self.patch_size != 0 or width % self.patch_size != 0:
            raise ValueError(
                f"DINOv2 input H/W must be divisible by patch_size={self.patch_size}, "
                f"got H={height}, W={width}."
            )
        patch_tokens = (height // self.patch_size) * (width // self.patch_size)
        return 1 + self.num_register_tokens + patch_tokens

    def normalize_images(self, images_01: torch.Tensor) -> torch.Tensor:
        if images_01.ndim != 4:
            raise ValueError(f"`images_01` must be [B,3,H,W], got {tuple(images_01.shape)}")
        if images_01.shape[1] != 3:
            raise ValueError(f"`images_01` channel dim must be 3, got {images_01.shape[1]}")
        mean = self._image_mean.to(device=images_01.device, dtype=images_01.dtype)
        std = self._image_std.to(device=images_01.device, dtype=images_01.dtype)
        return (images_01 - mean) / std

    def prefill_kv(self, first_frame_01: torch.Tensor) -> tuple[list[dict[str, torch.Tensor]], dict[str, Any]]:
        """Return per-layer DINOv2 visual K/V tensors shaped for MoT mixed attention."""
        if first_frame_01.ndim != 4:
            raise ValueError(
                f"`first_frame_01` must be [B,3,H,W] in [0,1], got {tuple(first_frame_01.shape)}"
            )
        batch_size, channels, height, width = first_frame_01.shape
        if channels != 3:
            raise ValueError(f"`first_frame_01` channel dim must be 3, got {channels}.")

        expected_seq_len = self.expected_sequence_length(int(height), int(width))
        pixel_values = self.normalize_images(first_frame_01)
        hidden_states = self.model.embeddings(pixel_values)
        if int(hidden_states.shape[1]) != expected_seq_len:
            raise ValueError(
                "Unexpected DINOv2 token count: "
                f"got {hidden_states.shape[1]}, expected {expected_seq_len} "
                f"for HxW=({height},{width}) and patch_size={self.patch_size}."
            )

        kv_cache: list[dict[str, torch.Tensor]] = []
        for layer_idx, block in enumerate(self.blocks):
            attn_input = block.norm1(hidden_states)
            attention = block.attention.attention
            k = attention.key(attn_input)
            v = attention.value(attn_input)
            if k.shape != (batch_size, expected_seq_len, self.num_heads * self.attn_head_dim):
                raise ValueError(
                    f"DINOv2 K shape mismatch at layer {layer_idx}: got {tuple(k.shape)}."
                )
            if v.shape != k.shape:
                raise ValueError(
                    f"DINOv2 V shape mismatch at layer {layer_idx}: got {tuple(v.shape)} vs K {tuple(k.shape)}."
                )
            kv_cache.append({"k": k, "v": v})

            def _block_forward(x: torch.Tensor, _block=block) -> torch.Tensor:
                return _block(x, None, False)[0]

            if self.use_gradient_checkpointing and self.training:
                hidden_states = torch.utils.checkpoint.checkpoint(
                    _block_forward,
                    hidden_states,
                    use_reentrant=False,
                )
            else:
                hidden_states = _block_forward(hidden_states)

        return kv_cache, {
            "seq_len": expected_seq_len,
            "grid_size": (height // self.patch_size, width // self.patch_size),
            "tokens_per_frame": expected_seq_len,
        }

    def forward(self, first_frame_01: torch.Tensor) -> torch.Tensor:
        pixel_values = self.normalize_images(first_frame_01)
        return self.model(pixel_values=pixel_values, return_dict=True).last_hidden_state


class FastWAMDinoActionOnly(nn.Module):
    """Action-only asymmetric MoT with trainable DINOv2 visual K/V and ActionDiT queries."""

    action_only_training = True

    def __init__(
        self,
        vision_expert: Dinov2WithRegistersVisionAdapter,
        action_expert: ActionDiT,
        mot: MoT,
        text_dim: int,
        proprio_dim: Optional[int] = None,
        device: str = "cpu",
        torch_dtype: torch.dtype = torch.float32,
        action_train_shift: float = 5.0,
        action_infer_shift: float = 5.0,
        action_num_train_timesteps: int = 1000,
        loss_lambda_action: float = 1.0,
    ):
        super().__init__()
        self.vision_expert = vision_expert
        # Trainer compatibility: it treats `dit.mixtures["video"]` as the visual expert.
        self.video_expert = vision_expert
        self.action_expert = action_expert
        self.mot = mot
        self.dit = self.mot

        self.text_dim = int(text_dim)
        self.proprio_dim = None if proprio_dim is None else int(proprio_dim)
        if self.proprio_dim is not None:
            self.proprio_encoder = nn.Linear(self.proprio_dim, self.text_dim).to(torch_dtype)
        else:
            self.proprio_encoder = None

        self.train_action_scheduler = WanContinuousFlowMatchScheduler(
            num_train_timesteps=action_num_train_timesteps,
            shift=action_train_shift,
        )
        self.infer_action_scheduler = WanContinuousFlowMatchScheduler(
            num_train_timesteps=action_num_train_timesteps,
            shift=action_infer_shift,
        )
        self.train_scheduler = self.train_action_scheduler
        self.infer_scheduler = self.infer_action_scheduler

        self.device = torch.device(device)
        self.torch_dtype = torch_dtype
        self.loss_lambda_action = float(loss_lambda_action)
        self.model_paths: dict[str, Any] = {}
        self.to(self.device)

    @classmethod
    def from_pretrained(
        cls,
        vision_model_id: str,
        action_dit_config: dict[str, Any],
        action_dit_pretrained_path: Optional[str] = None,
        skip_action_dit_load_from_pretrain: bool = False,
        load_vision_pretrained: bool = True,
        vision_attn_implementation: Optional[str] = None,
        device: str = "cuda",
        torch_dtype: torch.dtype = torch.bfloat16,
        proprio_dim: Optional[int] = None,
        mot_checkpoint_mixed_attn: bool = True,
        registers: Optional[dict[str, Any]] = None,
        action_train_shift: float = 5.0,
        action_infer_shift: float = 5.0,
        action_num_train_timesteps: int = 1000,
        loss_lambda_action: float = 1.0,
    ) -> "FastWAMDinoActionOnly":
        register_cfg = registers or {}
        if bool(register_cfg.get("enabled", False)):
            raise ValueError(
                "FastWAMDinoActionOnly keeps DINOv2 native register tokens but disables "
                "FastWAM typed MoT registers. Set `model.registers.enabled=false`."
            )

        if action_dit_config is None:
            raise ValueError("`action_dit_config` is required for FastWAMDinoActionOnly.")
        action_cfg = dict(action_dit_config)
        vision_expert = Dinov2WithRegistersVisionAdapter(
            model_id=vision_model_id,
            device=device,
            torch_dtype=torch_dtype,
            load_pretrained=load_vision_pretrained,
            attn_implementation=vision_attn_implementation,
            use_gradient_checkpointing=bool(action_cfg.get("use_gradient_checkpointing", False)),
        )
        action_expert = ActionDiT.from_pretrained(
            action_dit_config=action_cfg,
            action_dit_pretrained_path=action_dit_pretrained_path,
            skip_dit_load_from_pretrain=bool(skip_action_dit_load_from_pretrain),
            device=device,
            torch_dtype=torch_dtype,
        )

        if int(action_expert.num_heads) != int(vision_expert.num_heads):
            raise ValueError("ActionDiT `num_heads` must match DINOv2 for mixed attention.")
        if int(action_expert.attn_head_dim) != int(vision_expert.attn_head_dim):
            raise ValueError("ActionDiT `attn_head_dim` must match DINOv2 for mixed attention.")
        if int(len(action_expert.blocks)) != int(vision_expert.num_layers):
            raise ValueError("ActionDiT `num_layers` must match DINOv2.")

        mot = MoT(
            mixtures={"video": vision_expert, "action": action_expert},
            mot_checkpoint_mixed_attn=mot_checkpoint_mixed_attn,
            num_readability_registers=0,
            num_dynamics_registers=0,
        )
        model = cls(
            vision_expert=vision_expert,
            action_expert=action_expert,
            mot=mot,
            text_dim=int(action_cfg["text_dim"]),
            proprio_dim=proprio_dim,
            device=device,
            torch_dtype=torch_dtype,
            action_train_shift=action_train_shift,
            action_infer_shift=action_infer_shift,
            action_num_train_timesteps=action_num_train_timesteps,
            loss_lambda_action=loss_lambda_action,
        )
        model.model_paths = {
            "vision_model": vision_model_id,
            "action_dit_backbone": (
                "SKIPPED_PRETRAIN" if skip_action_dit_load_from_pretrain else action_dit_pretrained_path
            ),
        }
        return model

    def to(self, *args, **kwargs):
        super().to(*args, **kwargs)
        self.mot.to(*args, **kwargs)
        return self

    @staticmethod
    def _frame_to_unit_range(frame: torch.Tensor) -> torch.Tensor:
        if frame.detach().amin().item() < -0.05:
            return ((frame.clamp(-1.0, 1.0) + 1.0) * 0.5).clamp(0.0, 1.0)
        return frame.clamp(0.0, 1.0)

    def _append_proprio_to_context(
        self,
        context: torch.Tensor,
        context_mask: torch.Tensor,
        proprio: Optional[torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.proprio_encoder is None or proprio is None:
            return context, context_mask
        if proprio.ndim != 2:
            raise ValueError(f"`proprio` must be 2D [B,D], got {tuple(proprio.shape)}")
        if self.proprio_dim is None or proprio.shape[1] != self.proprio_dim:
            raise ValueError(
                f"`proprio` last dim must be {self.proprio_dim}, got {proprio.shape[1]}"
            )
        proprio_token = self.proprio_encoder(
            proprio.to(device=self.device, dtype=context.dtype).unsqueeze(1)
        ).to(dtype=context.dtype)
        proprio_mask = torch.ones((context_mask.shape[0], 1), dtype=torch.bool, device=context_mask.device)
        return (
            torch.cat([context, proprio_token], dim=1),
            torch.cat([context_mask, proprio_mask], dim=1),
        )

    def build_inputs(self, sample: dict[str, Any]) -> dict[str, Any]:
        if "video" not in sample:
            raise ValueError("`sample['video']` is required for DINOv2 action-only training.")
        if "action" not in sample:
            raise ValueError("`sample['action']` is required for DINOv2 action-only training.")
        if "context" not in sample or "context_mask" not in sample:
            raise ValueError("DINOv2 action-only training requires cached `context` and `context_mask`.")

        video = sample["video"]
        action = sample["action"]
        context = sample["context"]
        context_mask = sample["context_mask"]
        proprio = sample.get("proprio", None)

        if video.ndim != 5:
            raise ValueError(f"`sample['video']` must be [B,3,T,H,W], got {tuple(video.shape)}")
        if video.shape[1] != 3:
            raise ValueError(f"`sample['video']` channel dim must be 3, got {video.shape[1]}")
        if video.shape[2] < 1:
            raise ValueError("`sample['video']` must contain at least one frame.")

        if action.ndim != 3:
            raise ValueError(f"`sample['action']` must be [B,T,A], got {tuple(action.shape)}")
        if int(action.shape[2]) != int(self.action_expert.action_dim):
            raise ValueError(
                f"`sample['action']` dim must be {self.action_expert.action_dim}, got {action.shape[2]}"
            )
        if int(action.shape[0]) != int(video.shape[0]):
            raise ValueError(f"Batch mismatch between video and action: {video.shape[0]} vs {action.shape[0]}")

        if context.ndim != 3 or context_mask.ndim != 2:
            raise ValueError(
                f"`context/context_mask` must be [B,L,D]/[B,L], got {tuple(context.shape)} and {tuple(context_mask.shape)}"
            )
        if int(context.shape[0]) != int(video.shape[0]) or int(context_mask.shape[0]) != int(video.shape[0]):
            raise ValueError("Batch mismatch between video and text context.")
        if int(context.shape[2]) != self.text_dim:
            raise ValueError(f"`context` dim must be {self.text_dim}, got {context.shape[2]}")

        first_frame = video[:, :, 0].to(device=self.device, dtype=self.torch_dtype, non_blocking=True)
        first_frame = ((first_frame.clamp(-1.0, 1.0) + 1.0) * 0.5).clamp(0.0, 1.0)
        action = action.to(device=self.device, dtype=self.torch_dtype, non_blocking=True)
        context = context.to(device=self.device, dtype=self.torch_dtype, non_blocking=True)
        context_mask = context_mask.to(device=self.device, dtype=torch.bool, non_blocking=True)

        if self.proprio_encoder is not None:
            if proprio is None:
                raise ValueError("`sample['proprio']` is required when `proprio_dim` is enabled.")
            if proprio.ndim != 3:
                raise ValueError(f"`sample['proprio']` must be [B,T,D], got {tuple(proprio.shape)}")
            if int(proprio.shape[2]) != int(self.proprio_dim):
                raise ValueError(f"`sample['proprio']` dim must be {self.proprio_dim}, got {proprio.shape[2]}")
            context, context_mask = self._append_proprio_to_context(
                context=context,
                context_mask=context_mask,
                proprio=proprio[:, 0, :].to(device=self.device, dtype=self.torch_dtype, non_blocking=True),
            )

        action_is_pad = sample.get("action_is_pad", None)
        if action_is_pad is not None:
            if action_is_pad.ndim != 2:
                raise ValueError(f"`sample['action_is_pad']` must be [B,T], got {tuple(action_is_pad.shape)}")
            if tuple(action_is_pad.shape) != tuple(action.shape[:2]):
                raise ValueError(
                    f"`action_is_pad` shape mismatch: got {tuple(action_is_pad.shape)} vs {tuple(action.shape[:2])}"
                )
            action_is_pad = action_is_pad.to(device=self.device, dtype=torch.bool, non_blocking=True)

        return {
            "first_frame": first_frame,
            "action": action,
            "action_is_pad": action_is_pad,
            "context": context,
            "context_mask": context_mask,
        }

    @staticmethod
    def _build_action_attention_mask(
        visual_seq_len: int,
        action_seq_len: int,
        device: torch.device,
    ) -> torch.Tensor:
        total = int(visual_seq_len) + int(action_seq_len)
        mask = torch.zeros((total, total), dtype=torch.bool, device=device)
        mask[visual_seq_len:, :total] = True
        return mask

    def _predict_action_with_cache(
        self,
        latents_action: torch.Tensor,
        timestep_action: torch.Tensor,
        context: torch.Tensor,
        context_mask: torch.Tensor,
        visual_kv_cache: list[dict[str, torch.Tensor]],
        attention_mask: torch.Tensor,
        visual_seq_len: int,
    ) -> torch.Tensor:
        action_pre = self.action_expert.pre_dit(
            action_tokens=latents_action,
            timestep=timestep_action,
            context=context,
            context_mask=context_mask,
        )
        action_tokens = self.mot.forward_action_with_video_cache(
            action_tokens=action_pre["tokens"],
            action_freqs=action_pre["freqs"],
            action_t_mod=action_pre["t_mod"],
            action_context_payload={
                "context": action_pre["context"],
                "mask": action_pre["context_mask"],
            },
            video_kv_cache=visual_kv_cache,
            attention_mask=attention_mask,
            video_seq_len=visual_seq_len,
            trace_video_seq_len=visual_seq_len,
        )
        return self.action_expert.post_dit(action_tokens, action_pre)

    def training_loss(self, sample: dict[str, Any], tiled: bool = False):
        del tiled
        inputs = self.build_inputs(sample)
        first_frame = inputs["first_frame"]
        action = inputs["action"]
        action_is_pad = inputs["action_is_pad"]
        context = inputs["context"]
        context_mask = inputs["context_mask"]
        batch_size = int(action.shape[0])

        visual_kv_cache, visual_meta = self.vision_expert.prefill_kv(first_frame)
        visual_seq_len = int(visual_meta["seq_len"])

        noise_action = torch.randn_like(action)
        timestep_action = self.train_action_scheduler.sample_training_t(
            batch_size=batch_size,
            device=self.device,
            dtype=action.dtype,
        )
        noisy_action = self.train_action_scheduler.add_noise(action, noise_action, timestep_action)
        target_action = self.train_action_scheduler.training_target(action, noise_action, timestep_action)

        attention_mask = self._build_action_attention_mask(
            visual_seq_len=visual_seq_len,
            action_seq_len=int(noisy_action.shape[1]),
            device=first_frame.device,
        )
        pred_action = self._predict_action_with_cache(
            latents_action=noisy_action,
            timestep_action=timestep_action,
            context=context,
            context_mask=context_mask,
            visual_kv_cache=visual_kv_cache,
            attention_mask=attention_mask,
            visual_seq_len=visual_seq_len,
        )

        action_loss_token = F.mse_loss(pred_action.float(), target_action.float(), reduction="none").mean(dim=2)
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
        loss_total = self.loss_lambda_action * loss_action
        return loss_total, {"loss_action": float(loss_total.detach().item())}

    @torch.no_grad()
    def infer_action(
        self,
        input_image: torch.Tensor,
        action_horizon: int,
        context: torch.Tensor,
        context_mask: torch.Tensor,
        proprio: Optional[torch.Tensor] = None,
        num_inference_steps: int = 20,
        sigma_shift: Optional[float] = None,
        seed: Optional[int] = None,
        rand_device: str = "cpu",
    ) -> torch.Tensor:
        self.eval()
        if input_image.ndim == 3:
            input_image = input_image.unsqueeze(0)
        if input_image.ndim != 4 or input_image.shape[0] != 1 or input_image.shape[1] != 3:
            raise ValueError(f"`input_image` must be [1,3,H,W] or [3,H,W], got {tuple(input_image.shape)}")
        if action_horizon <= 0:
            raise ValueError(f"`action_horizon` must be positive, got {action_horizon}.")

        first_frame = input_image.to(device=self.device, dtype=self.torch_dtype)
        first_frame = self._frame_to_unit_range(first_frame)

        if context.ndim == 2:
            context = context.unsqueeze(0)
        if context_mask.ndim == 1:
            context_mask = context_mask.unsqueeze(0)
        if context.ndim != 3 or context_mask.ndim != 2:
            raise ValueError(
                f"`context/context_mask` must be [B,L,D]/[B,L], got {tuple(context.shape)} and {tuple(context_mask.shape)}"
            )
        context = context.to(device=self.device, dtype=self.torch_dtype)
        context_mask = context_mask.to(device=self.device, dtype=torch.bool)
        if proprio is not None:
            if proprio.ndim == 1:
                proprio = proprio.unsqueeze(0)
            context, context_mask = self._append_proprio_to_context(
                context=context,
                context_mask=context_mask,
                proprio=proprio.to(device=self.device, dtype=self.torch_dtype),
            )

        generator = None if seed is None else torch.Generator(device=rand_device).manual_seed(seed)
        latents_action = torch.randn(
            (1, int(action_horizon), self.action_expert.action_dim),
            generator=generator,
            device=rand_device,
            dtype=torch.float32,
        ).to(device=self.device, dtype=self.torch_dtype)

        visual_kv_cache, visual_meta = self.vision_expert.prefill_kv(first_frame)
        visual_seq_len = int(visual_meta["seq_len"])
        attention_mask = self._build_action_attention_mask(
            visual_seq_len=visual_seq_len,
            action_seq_len=int(action_horizon),
            device=self.device,
        )

        infer_timesteps_action, infer_deltas_action = self.infer_action_scheduler.build_inference_schedule(
            num_inference_steps=num_inference_steps,
            device=self.device,
            dtype=latents_action.dtype,
            shift_override=sigma_shift,
        )
        for step_t_action, step_delta_action in zip(infer_timesteps_action, infer_deltas_action):
            timestep_action = step_t_action.unsqueeze(0).to(dtype=latents_action.dtype, device=self.device)
            pred_action = self._predict_action_with_cache(
                latents_action=latents_action,
                timestep_action=timestep_action,
                context=context,
                context_mask=context_mask,
                visual_kv_cache=visual_kv_cache,
                attention_mask=attention_mask,
                visual_seq_len=visual_seq_len,
            )
            latents_action = self.infer_action_scheduler.step(pred_action, step_delta_action, latents_action)
        return latents_action[0].detach().to(device="cpu", dtype=torch.float32)

    @torch.no_grad()
    def infer(
        self,
        prompt: Optional[str],
        input_image: torch.Tensor,
        num_frames: int,
        action_horizon: Optional[int] = None,
        context: Optional[torch.Tensor] = None,
        context_mask: Optional[torch.Tensor] = None,
        proprio: Optional[torch.Tensor] = None,
        num_inference_steps: int = 20,
        sigma_shift: Optional[float] = None,
        seed: Optional[int] = None,
        rand_device: str = "cpu",
        **kwargs,
    ) -> dict[str, Any]:
        del prompt, num_frames, kwargs
        if action_horizon is None:
            raise ValueError("`action_horizon` is required for DINOv2 action-only inference.")
        if context is None or context_mask is None:
            raise ValueError("DINOv2 action-only inference requires precomputed `context/context_mask`.")
        action = self.infer_action(
            input_image=input_image,
            action_horizon=int(action_horizon),
            context=context,
            context_mask=context_mask,
            proprio=proprio,
            num_inference_steps=num_inference_steps,
            sigma_shift=sigma_shift,
            seed=seed,
            rand_device=rand_device,
        )
        return {"action": action}

    def log_trainable_status(self):
        def _count(module: nn.Module, trainable_only: bool = False) -> int:
            params = module.parameters()
            if trainable_only:
                params = (p for p in params if p.requires_grad)
            return sum(p.numel() for p in params)

        logger.info(
            "FastWAMDinoActionOnly trainable status: DINOv2 vision %.3fB/%.3fB, "
            "ActionDiT %.3fB/%.3fB, typed_mot_registers=%s.",
            _count(self.vision_expert, True) / 1e9,
            _count(self.vision_expert, False) / 1e9,
            _count(self.action_expert, True) / 1e9,
            _count(self.action_expert, False) / 1e9,
            bool(getattr(self.mot, "typed_registers_enabled", False)),
        )

    def save_checkpoint(self, path, optimizer=None, step=None):
        payload = {
            "mot": self.mot.state_dict(),
            "step": step,
            "torch_dtype": str(self.torch_dtype),
            "action_only": True,
            "vision_model_id": self.vision_expert.model_id,
        }
        if self.proprio_encoder is not None:
            payload["proprio_encoder"] = self.proprio_encoder.state_dict()
        if optimizer is not None:
            payload["optimizer"] = optimizer.state_dict()
        torch.save(payload, path)

    def load_checkpoint(self, path, optimizer=None):
        payload = torch.load(path, map_location="cpu")
        if "mot" not in payload:
            raise ValueError(f"Checkpoint missing `mot` key for DINOv2 action-only model: {path}")
        incompatible = self.mot.load_state_dict(payload["mot"], strict=False)
        if incompatible.missing_keys or incompatible.unexpected_keys:
            logger.warning(
                "Loaded DINOv2 action-only checkpoint with missing=%s unexpected=%s",
                incompatible.missing_keys[:10],
                incompatible.unexpected_keys[:10],
            )
        if self.proprio_encoder is not None:
            if "proprio_encoder" in payload:
                self.proprio_encoder.load_state_dict(payload["proprio_encoder"], strict=True)
            else:
                logger.warning("Checkpoint has no `proprio_encoder`; keeping current params.")
        if optimizer is not None and "optimizer" in payload:
            optimizer.load_state_dict(payload["optimizer"])
        return payload

    def forward(self, *args, **kwargs):
        return self.infer(*args, **kwargs)
