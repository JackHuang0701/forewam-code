from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import Any, Optional

import torch

from .video_slots import normalize_video_layout, video_slot_slices


class VideoFeatureProbe:
    """Collect bounded frozen video hidden/K/V features during a MoT prefill."""

    def __init__(
        self,
        *,
        layers: Optional[Iterable[int]] = None,
        features: Sequence[str] = ("hidden", "k", "v"),
        token_groups: Sequence[str] = ("C", "F", "D"),
        token_pool: bool = True,
        frame_pool: bool = True,
        sketch_dim: int = 128,
        preserve_slots: bool = False,
        seed: int = 0,
    ) -> None:
        self.layers = None if layers is None else frozenset(int(layer) for layer in layers)
        self.features = tuple(str(feature).lower() for feature in features)
        invalid_features = sorted(set(self.features) - {"hidden", "k", "v"})
        if invalid_features:
            raise ValueError(f"Unsupported probe features: {invalid_features}.")
        self.token_groups = tuple(str(group).upper() for group in token_groups)
        invalid_groups = sorted(set(self.token_groups) - {"C", "R", "D", "F"})
        if invalid_groups:
            raise ValueError(f"Unsupported token groups: {invalid_groups}.")
        self.token_pool = bool(token_pool)
        self.frame_pool = bool(frame_pool)
        self.sketch_dim = int(sketch_dim)
        if self.sketch_dim < 0:
            raise ValueError(f"`sketch_dim` must be non-negative, got {self.sketch_dim}.")
        self.preserve_slots = bool(preserve_slots)
        self.seed = int(seed)
        self.metadata: dict[str, Any] = {}
        self.records: dict[tuple[int, str, str], dict[str, torch.Tensor]] = {}
        self._layout: Optional[dict[str, object]] = None
        self._slices: Optional[dict[str, slice]] = None
        self._tokens_per_frame: Optional[int] = None

    def begin_video(
        self,
        *,
        seq_len: int,
        tokens_per_frame: int,
        register_layout: Optional[Mapping[str, object]],
        path: str,
        sigma: float,
        grid_size: Optional[Sequence[int]] = None,
        extra_metadata: Optional[Mapping[str, Any]] = None,
    ) -> None:
        if self.records:
            raise RuntimeError("A VideoFeatureProbe instance records one video prefill; call reset() before reuse.")
        self._layout = normalize_video_layout(
            seq_len=seq_len,
            tokens_per_frame=tokens_per_frame,
            register_layout=register_layout,
        )
        self._slices = video_slot_slices(self._layout)
        self._tokens_per_frame = int(tokens_per_frame)
        self.metadata = {
            "path": str(path),
            "sigma": float(sigma),
            "seq_len": int(seq_len),
            "tokens_per_frame": int(tokens_per_frame),
            "register_layout": dict(self._layout),
            "grid_size": None if grid_size is None else [int(value) for value in grid_size],
            "hidden_position": "post_block",
            "kv_position": "pre_attention",
            "probe_seed": self.seed,
        }
        if extra_metadata is not None:
            self.metadata.update(dict(extra_metadata))

    def reset(self) -> None:
        self.metadata = {}
        self.records = {}
        self._layout = None
        self._slices = None
        self._tokens_per_frame = None

    def record_video_layer(
        self,
        *,
        layer_idx: int,
        hidden: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
    ) -> None:
        if self._layout is None or self._slices is None or self._tokens_per_frame is None:
            raise RuntimeError("VideoFeatureProbe.begin_video() must be called before recording layers.")
        layer_idx = int(layer_idx)
        if self.layers is not None and layer_idx not in self.layers:
            return
        tensors = {"hidden": hidden, "k": k, "v": v}
        seq_len = int(self.metadata["seq_len"])
        for name in self.features:
            tensor = tensors[name]
            if tensor.ndim != 3 or int(tensor.shape[1]) != seq_len:
                raise ValueError(
                    f"Probe tensor {name!r} at layer {layer_idx} must be [B,{seq_len},D], "
                    f"got {tuple(tensor.shape)}."
                )
            for group in self.token_groups:
                group_slice = self._slices[group]
                if group_slice.stop == group_slice.start:
                    continue
                selected = tensor[:, group_slice, :]
                record: dict[str, Any] = {
                    "slot_range": [int(group_slice.start), int(group_slice.stop)],
                }
                if self.token_pool:
                    record["token_pooled"] = self._offload(selected.float().mean(dim=1))
                if self.frame_pool and int(selected.shape[1]) % self._tokens_per_frame == 0:
                    frames = selected.reshape(
                        selected.shape[0],
                        selected.shape[1] // self._tokens_per_frame,
                        self._tokens_per_frame,
                        selected.shape[2],
                    )
                    record["frame_pooled"] = self._offload(frames.float().mean(dim=2))
                if self.sketch_dim > 0:
                    record["sketch"] = self._offload(
                        self._fixed_sketch(selected.float(), layer_idx=layer_idx, feature=name, group=group)
                    )
                if self.preserve_slots:
                    record["slots"] = self._offload(selected)
                self.records[(layer_idx, name, group)] = record

    @staticmethod
    def _offload(tensor: torch.Tensor) -> torch.Tensor:
        return tensor.detach().to(device="cpu").contiguous()

    def _fixed_sketch(
        self,
        tensor: torch.Tensor,
        *,
        layer_idx: int,
        feature: str,
        group: str,
    ) -> torch.Tensor:
        # Project features first, then signed-hash tokens into bins. This keeps
        # memory bounded without constructing a flattened token-by-feature matrix.
        batch_size, token_count, hidden_dim = tensor.shape
        projected_dim = min(16, hidden_dim, self.sketch_dim)
        token_bins = max(1, self.sketch_dim // projected_dim)
        stable_offset = {"hidden": 11, "k": 23, "v": 37}[feature] + {"C": 3, "R": 5, "D": 7, "F": 13}[group]
        generator = torch.Generator(device=tensor.device).manual_seed(
            self.seed + 1009 * int(layer_idx) + stable_offset
        )
        projection = torch.randn(
            hidden_dim,
            projected_dim,
            generator=generator,
            device=tensor.device,
            dtype=tensor.dtype,
        ) / float(hidden_dim) ** 0.5
        projected = tensor @ projection
        token_index = torch.arange(token_count, device=tensor.device, dtype=torch.int64)
        bins = (token_index * 1103515245 + self.seed + stable_offset) % token_bins
        signs = (((token_index * 214013 + stable_offset) % 2) * 2 - 1).to(dtype=tensor.dtype)
        output = tensor.new_zeros((batch_size, token_bins, projected_dim))
        output.scatter_add_(
            1,
            bins.view(1, -1, 1).expand(batch_size, -1, projected_dim),
            projected * signs.view(1, -1, 1),
        )
        flat = output.flatten(1)
        if flat.shape[1] < self.sketch_dim:
            flat = torch.nn.functional.pad(flat, (0, self.sketch_dim - flat.shape[1]))
        return flat[:, : self.sketch_dim]

    def summary(self) -> dict[str, Any]:
        return {
            "metadata": dict(self.metadata),
            "records": {
                f"layer_{layer_idx:02d}/{feature}/{group}": {
                    "slot_range": list(record.get("slot_range", [])),
                    **{
                        name: {"shape": list(tensor.shape), "dtype": str(tensor.dtype)}
                        for name, tensor in record.items()
                        if isinstance(tensor, torch.Tensor)
                    },
                }
                for (layer_idx, feature, group), record in sorted(self.records.items())
            },
        }
