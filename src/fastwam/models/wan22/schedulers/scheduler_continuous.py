from typing import Sequence

import torch


class WanContinuousFlowMatchScheduler:
    """Continuous-time Flow-Matching scheduler with shift-based sampling."""

    def __init__(self, num_train_timesteps: int = 1000, shift: float = 5.0, eps: float = 1e-10):
        if num_train_timesteps <= 0:
            raise ValueError(f"`num_train_timesteps` must be positive, got {num_train_timesteps}")
        if shift <= 0:
            raise ValueError(f"`shift` must be positive, got {shift}")
        self.num_train_timesteps = int(num_train_timesteps)
        self.shift = float(shift)
        self.eps = float(eps)
        self._y_min, self._weight_norm_const = self._precompute_training_weight_stats()

    @staticmethod
    def _phi(u: torch.Tensor, shift: float) -> torch.Tensor:
        return shift * u / (1.0 + (shift - 1.0) * u)

    def _precompute_training_weight_stats(self) -> tuple[float, float]:
        steps = self.num_train_timesteps
        u_grid = torch.linspace(1.0, 0.0, steps + 1, dtype=torch.float64)[:-1]
        t_grid = self._phi(u_grid, self.shift) * float(steps)
        y_grid = torch.exp(-2.0 * ((t_grid - (steps / 2.0)) / steps) ** 2)
        y_min = float(y_grid.min().item())
        y_shifted_grid = y_grid - y_min
        norm_const = float(y_shifted_grid.mean().item())
        return y_min, norm_const

    def sample_training_t(self, batch_size: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        if batch_size <= 0:
            raise ValueError(f"`batch_size` must be positive, got {batch_size}")
        u = torch.rand((batch_size,), device=device, dtype=torch.float32)
        sigma = self._phi(u, self.shift)
        timestep = sigma * float(self.num_train_timesteps)
        return timestep.to(dtype=dtype)

    def training_weight(self, timestep: torch.Tensor) -> torch.Tensor:
        t = timestep.to(dtype=torch.float32)
        steps = float(self.num_train_timesteps)
        y = torch.exp(-2.0 * ((t - (steps / 2.0)) / steps) ** 2)
        y_shifted = y - self._y_min
        weight = y_shifted / (self._weight_norm_const + self.eps)
        if weight.numel() == 1:
            return weight.reshape(())
        return weight

    def add_noise(self, original_samples: torch.Tensor, noise: torch.Tensor, timestep: torch.Tensor) -> torch.Tensor:
        sigma = (timestep / float(self.num_train_timesteps)).to(
            original_samples.device, dtype=original_samples.dtype
        )
        if sigma.ndim == 0:
            return (1 - sigma) * original_samples + sigma * noise
        sigma = sigma.view(-1, *([1] * (original_samples.ndim - 1)))
        return (1 - sigma) * original_samples + sigma * noise

    @staticmethod
    def training_target(sample: torch.Tensor, noise: torch.Tensor, timestep: torch.Tensor) -> torch.Tensor:
        del timestep
        return noise - sample

    def build_inference_schedule(
        self,
        num_inference_steps: int,
        device: torch.device,
        dtype: torch.dtype,
        shift_override: float | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Keep the pre-existing float32 construction order, then cast the
        # returned scheduler tensors.  This preserves bf16/fp16 values from
        # the original implementation while exposing full-precision nodes to
        # callers that need explicit anchors.
        sigma_nodes = self.build_sigma_nodes(
            num_inference_steps=num_inference_steps,
            device=device,
            dtype=torch.float32,
            shift_override=shift_override,
        )
        timesteps, deltas = self.build_schedule_from_sigma_nodes(sigma_nodes)
        return timesteps.to(dtype=dtype), deltas.to(dtype=dtype)

    def build_schedule_from_sigma_nodes(
        self,
        sigma_nodes: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Convert an explicit decreasing sigma-node path into scheduler inputs."""
        if sigma_nodes.ndim != 1 or sigma_nodes.numel() < 2:
            raise ValueError("`sigma_nodes` must be 1D and contain at least two nodes.")
        if not torch.all(sigma_nodes[:-1] > sigma_nodes[1:]):
            raise ValueError("`sigma_nodes` must be strictly decreasing.")
        timesteps = sigma_nodes[:-1] * float(self.num_train_timesteps)
        deltas = sigma_nodes[1:] - sigma_nodes[:-1]
        return timesteps, deltas

    def build_sigma_nodes(
        self,
        num_inference_steps: int,
        device: torch.device,
        dtype: torch.dtype,
        shift_override: float | None = None,
    ) -> torch.Tensor:
        """Return all inference sigma nodes, including the final zero node."""
        if num_inference_steps <= 0:
            raise ValueError(f"`num_inference_steps` must be positive, got {num_inference_steps}")
        shift = self.shift if shift_override is None else float(shift_override)
        if shift <= 0:
            raise ValueError(f"`shift` must be positive, got {shift}")

        u_steps = torch.linspace(1.0, 0.0, num_inference_steps + 1, device=device, dtype=torch.float32)
        return self._phi(u_steps, shift).to(dtype=dtype)

    def build_indexed_inference_schedule(
        self,
        reference_num_inference_steps: int,
        anchor_indices: Sequence[int],
        device: torch.device,
        dtype: torch.dtype,
        shift_override: float | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Build a coarser schedule by selecting nodes from a reference schedule."""
        indices = [int(index) for index in anchor_indices]
        if len(indices) < 2:
            raise ValueError("`anchor_indices` must contain at least two entries")
        if indices[0] != 0:
            raise ValueError("`anchor_indices` must start at 0")
        if indices[-1] != int(reference_num_inference_steps):
            raise ValueError(
                "The final anchor index must equal `reference_num_inference_steps`, "
                f"got {indices[-1]} and {reference_num_inference_steps}"
            )
        if any(left >= right for left, right in zip(indices, indices[1:])):
            raise ValueError("`anchor_indices` must be strictly increasing")

        reference_nodes = self.build_sigma_nodes(
            num_inference_steps=reference_num_inference_steps,
            device=device,
            dtype=dtype,
            shift_override=shift_override,
        )
        index_tensor = torch.tensor(indices, device=device, dtype=torch.long)
        sigma_nodes = reference_nodes.index_select(0, index_tensor)
        return self.build_schedule_from_sigma_nodes(sigma_nodes)

    @staticmethod
    def step(model_output: torch.Tensor, delta: torch.Tensor, sample: torch.Tensor) -> torch.Tensor:
        delta = delta.to(sample.device, dtype=sample.dtype)
        if delta.ndim == 0:
            return sample + model_output * delta
        delta = delta.view(-1, *([1] * (sample.ndim - 1)))
        return sample + model_output * delta
