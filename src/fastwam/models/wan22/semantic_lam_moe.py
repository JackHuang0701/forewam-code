"""Instruction-conditioned residual mixture for LA distillation."""

import math
from collections.abc import Mapping
from typing import Any

import torch
import torch.nn as nn


class SemanticResidualLAMoE(nn.Module):
    """Add a bounded, task-conditioned residual to a shared LA prediction."""

    _DEFAULTS = {
        "enabled": False,
        "semantic_dim": 256,
        "num_experts": 4,
        "expert_hidden_dim": 256,
        "router_input": "context_d",
        "router_mode": "learned",
        "temperature": 1.0,
        "residual_scale_max": 0.25,
        "residual_scale_init": 0.1,
    }

    @classmethod
    def normalize_config(cls, config: Mapping[str, Any] | None) -> dict[str, Any]:
        raw = dict(config or {})
        normalized = dict(cls._DEFAULTS)
        unknown = sorted(set(raw) - set(normalized))
        if unknown:
            raise ValueError(
                f"Unknown `model.semantic_lam_moe` keys: {unknown}. "
                f"Allowed keys: {sorted(normalized)}"
            )
        normalized.update(raw)
        normalized["enabled"] = bool(normalized["enabled"])
        normalized["semantic_dim"] = int(normalized["semantic_dim"])
        normalized["num_experts"] = int(normalized["num_experts"])
        normalized["expert_hidden_dim"] = int(normalized["expert_hidden_dim"])
        normalized["router_input"] = str(normalized["router_input"]).strip().lower()
        normalized["router_mode"] = str(normalized["router_mode"]).strip().lower()
        normalized["temperature"] = float(normalized["temperature"])
        normalized["residual_scale_max"] = float(normalized["residual_scale_max"])
        normalized["residual_scale_init"] = float(normalized["residual_scale_init"])

        if normalized["semantic_dim"] <= 0:
            raise ValueError("`semantic_dim` must be positive.")
        if normalized["num_experts"] <= 0:
            raise ValueError("`num_experts` must be positive.")
        if normalized["expert_hidden_dim"] <= 0:
            raise ValueError("`expert_hidden_dim` must be positive.")
        if normalized["router_input"] not in {"context", "context_d"}:
            raise ValueError("`router_input` must be 'context' or 'context_d'.")
        if normalized["router_mode"] not in {"learned", "uniform"}:
            raise ValueError("`router_mode` must be 'learned' or 'uniform'.")
        if normalized["temperature"] <= 0.0:
            raise ValueError("`temperature` must be positive.")
        if normalized["residual_scale_max"] <= 0.0:
            raise ValueError("`residual_scale_max` must be positive.")
        if not 0.0 < normalized["residual_scale_init"] < normalized["residual_scale_max"]:
            raise ValueError(
                "`residual_scale_init` must be strictly between 0 and `residual_scale_max`."
            )
        return normalized

    def __init__(
        self,
        dynamics_dim: int,
        text_dim: int,
        latent_dim: int,
        config: Mapping[str, Any] | None = None,
        torch_dtype: torch.dtype = torch.float32,
    ):
        super().__init__()
        self.config = self.normalize_config(config)
        self.dynamics_dim = int(dynamics_dim)
        self.text_dim = int(text_dim)
        self.latent_dim = int(latent_dim)
        self.semantic_dim = self.config["semantic_dim"]
        self.num_experts = self.config["num_experts"]
        self.router_input = self.config["router_input"]
        self.router_mode = self.config["router_mode"]
        self.temperature = self.config["temperature"]
        self.residual_scale_max = self.config["residual_scale_max"]

        self.semantic_projection = nn.Sequential(
            nn.LayerNorm(self.text_dim),
            nn.Linear(self.text_dim, self.semantic_dim),
            nn.SiLU(),
        ).to(torch_dtype)
        self.dynamics_norm = nn.LayerNorm(self.dynamics_dim).to(torch_dtype)
        hidden_dim = self.dynamics_dim + self.semantic_dim
        router_dim = self.semantic_dim if self.router_input == "context" else hidden_dim
        self.router = nn.Linear(router_dim, self.num_experts).to(torch_dtype)
        self.scale_head = nn.Linear(hidden_dim, 1).to(torch_dtype)
        self.experts = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(hidden_dim, self.config["expert_hidden_dim"]),
                    nn.SiLU(),
                    nn.Linear(self.config["expert_hidden_dim"], self.latent_dim),
                ).to(torch_dtype)
                for _ in range(self.num_experts)
            ]
        )
        self._reset_residual_parameters()

    def _reset_residual_parameters(self) -> None:
        init_scale = self.config["residual_scale_init"]
        max_scale = self.config["residual_scale_max"]
        init_logit = math.log(init_scale / (max_scale - init_scale))
        nn.init.zeros_(self.scale_head.weight)
        nn.init.constant_(self.scale_head.bias, init_logit)
        for expert in self.experts:
            final = expert[-1]
            nn.init.zeros_(final.weight)
            nn.init.zeros_(final.bias)

    @staticmethod
    def _masked_mean(context: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        if context.ndim != 3 or mask.ndim != 2:
            raise ValueError(
                "Semantic LA context must be [B,L,D] and mask must be [B,L]; "
                f"got context={tuple(context.shape)} mask={tuple(mask.shape)}."
            )
        if context.shape[:2] != mask.shape:
            raise ValueError(
                "Semantic LA context/mask shape mismatch: "
                f"context={tuple(context.shape)} mask={tuple(mask.shape)}."
            )
        weights = mask.to(device=context.device, dtype=context.dtype).unsqueeze(-1)
        denominator = weights.sum(dim=1).clamp_min(1.0)
        return (context * weights).sum(dim=1) / denominator

    def forward(
        self,
        d_global: torch.Tensor,
        shared_latent: torch.Tensor,
        context: torch.Tensor,
        semantic_context_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        if d_global.ndim != 2 or shared_latent.ndim != 2:
            raise ValueError(
                "Semantic LA MoE expects d_global/shared_latent as [B,D]; "
                f"got d_global={tuple(d_global.shape)} shared={tuple(shared_latent.shape)}."
            )
        if d_global.shape[0] != shared_latent.shape[0]:
            raise ValueError("Semantic LA MoE batch size mismatch between D features and shared LA.")
        context_dtype = self.semantic_projection[1].weight.dtype
        context = context.to(dtype=context_dtype)
        d_global = d_global.to(dtype=self.dynamics_norm.weight.dtype)
        shared_latent = shared_latent.to(dtype=d_global.dtype)
        c_global = self._masked_mean(context, semantic_context_mask)
        c_sem = self.semantic_projection(c_global)
        d_norm = self.dynamics_norm(d_global)
        h = torch.cat([d_norm, c_sem], dim=-1)

        if self.router_mode == "uniform":
            router_weights = h.new_full(
                (h.shape[0], self.num_experts),
                1.0 / self.num_experts,
            )
        else:
            router_input = c_sem if self.router_input == "context" else h
            router_logits = self.router(router_input)
            router_weights = torch.softmax(router_logits / self.temperature, dim=-1)

        residuals = torch.stack([expert(h) for expert in self.experts], dim=1)
        z_residual = (router_weights.unsqueeze(-1) * residuals).sum(dim=1)
        scale = self.residual_scale_max * torch.sigmoid(self.scale_head(h))
        prediction = (shared_latent + scale * z_residual).unsqueeze(1)

        entropy = -(
            router_weights.clamp_min(torch.finfo(router_weights.dtype).tiny)
            * router_weights.clamp_min(torch.finfo(router_weights.dtype).tiny).log()
        ).sum(dim=-1)
        diagnostics = {
            "router_weights": router_weights,
            "router_entropy": entropy,
            "router_argmax": router_weights.argmax(dim=-1),
            "scale": scale.squeeze(-1),
            "residual_latent": z_residual,
            "shared_latent": shared_latent,
        }
        return prediction, diagnostics
