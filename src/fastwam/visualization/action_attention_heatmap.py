from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable, Optional

import numpy as np
import torch
from PIL import Image, ImageDraw


def _as_index_set(
    values: Any,
    *,
    count: Optional[int] = None,
    default_all: bool = True,
) -> Optional[set[int]]:
    """Normalize Hydra/list/string index selectors into a concrete set."""
    if values is None:
        return None if default_all else set()
    if isinstance(values, str):
        key = values.strip().lower()
        if key in {"all", "*"}:
            return None
        if key in {"none", ""}:
            return set()
        if key == "first":
            return {0}
        if key == "last":
            if count is None:
                return {-1}
            return {count - 1}
        values = [chunk.strip() for chunk in key.split(",") if chunk.strip()]
    elif isinstance(values, (int, np.integer)):
        values = [int(values)]
    elif not isinstance(values, Iterable):
        raise TypeError(f"Unsupported index selector type: {type(values)}")

    result: set[int] = set()
    for value in values:
        idx = int(value)
        if idx < 0 and count is not None:
            idx = count + idx
        result.add(idx)
    return result


def _to_python(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    return value


def _image_to_uint8_rgb(image: Any, fallback_size: tuple[int, int] = (448, 224)) -> np.ndarray:
    """Convert a PIL/numpy/torch image into uint8 RGB HWC."""
    if image is None:
        width, height = fallback_size
        return np.full((height, width, 3), 127, dtype=np.uint8)

    if isinstance(image, Image.Image):
        return np.asarray(image.convert("RGB"), dtype=np.uint8)

    if torch.is_tensor(image):
        array = image.detach().to(device="cpu", dtype=torch.float32).numpy()
    else:
        array = np.asarray(image)

    if array.ndim == 4:
        if array.shape[0] != 1:
            array = array[0:1]
        array = array[0]
    if array.ndim != 3:
        raise ValueError(f"Expected image with 3 dims after squeeze, got shape {array.shape}.")

    if array.shape[0] in (1, 3) and array.shape[-1] not in (1, 3):
        array = np.transpose(array, (1, 2, 0))
    if array.shape[-1] == 1:
        array = np.repeat(array, 3, axis=-1)
    if array.shape[-1] != 3:
        raise ValueError(f"Expected RGB image, got shape {array.shape}.")

    array = array.astype(np.float32, copy=False)
    if array.min() < -0.05:
        array = (array + 1.0) * 127.5
    elif array.max() <= 1.5:
        array = array * 255.0
    return np.clip(array, 0, 255).astype(np.uint8)


def _normalize_map(values: np.ndarray, method: str = "percentile") -> np.ndarray:
    values = np.asarray(values, dtype=np.float32)
    values = np.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0)
    if values.size == 0:
        return values

    key = str(method).strip().lower()
    if key in {"log", "log_normalize"}:
        values = np.log1p(np.maximum(values, 0.0))
        lo, hi = float(values.min()), float(values.max())
    elif key in {"percentile", "pctl"}:
        lo, hi = np.percentile(values, [1.0, 99.0]).astype(float)
    else:
        lo, hi = float(values.min()), float(values.max())

    if not math.isfinite(lo) or not math.isfinite(hi) or hi <= lo:
        return np.zeros_like(values, dtype=np.float32)
    return np.clip((values - lo) / (hi - lo), 0.0, 1.0).astype(np.float32)


def _jet_colormap(x: np.ndarray) -> np.ndarray:
    """Small matplotlib-free jet-style colormap."""
    x = np.clip(x, 0.0, 1.0)
    r = np.clip(1.5 - np.abs(4.0 * x - 3.0), 0.0, 1.0)
    g = np.clip(1.5 - np.abs(4.0 * x - 2.0), 0.0, 1.0)
    b = np.clip(1.5 - np.abs(4.0 * x - 1.0), 0.0, 1.0)
    return np.stack([r, g, b], axis=-1)


def _hot_colormap(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0.0, 1.0)
    r = np.clip(3.0 * x, 0.0, 1.0)
    g = np.clip(3.0 * x - 1.0, 0.0, 1.0)
    b = np.clip(3.0 * x - 2.0, 0.0, 1.0)
    return np.stack([r, g, b], axis=-1)


def _apply_colormap(x: np.ndarray, cmap: str) -> np.ndarray:
    key = str(cmap).strip().lower()
    if key == "hot":
        rgb = _hot_colormap(x)
    elif key in {"gray", "grey", "grayscale"}:
        rgb = np.repeat(np.clip(x, 0.0, 1.0)[..., None], 3, axis=-1)
    else:
        rgb = _jet_colormap(x)
    return np.clip(rgb * 255.0, 0, 255).astype(np.uint8)


def _resize_attention_map(attn_map: np.ndarray, image_size: tuple[int, int]) -> np.ndarray:
    width, height = image_size
    map_img = Image.fromarray((np.clip(attn_map, 0.0, 1.0) * 255.0).astype(np.uint8), mode="L")
    map_img = map_img.resize((width, height), resample=Image.Resampling.BICUBIC)
    return np.asarray(map_img, dtype=np.float32) / 255.0


def _overlay_heatmap(
    raw_image: np.ndarray,
    attn_map: np.ndarray,
    *,
    alpha: float,
    cmap: str,
    draw_grid: bool,
    grid_hw: tuple[int, int],
) -> Image.Image:
    raw = np.asarray(raw_image, dtype=np.uint8)
    height, width = raw.shape[:2]
    attn_up = _resize_attention_map(attn_map, (width, height))
    heat = _apply_colormap(attn_up, cmap)
    alpha = float(np.clip(alpha, 0.0, 1.0))
    overlay = np.clip((1.0 - alpha) * raw.astype(np.float32) + alpha * heat.astype(np.float32), 0, 255)
    image = Image.fromarray(overlay.astype(np.uint8), mode="RGB")

    if draw_grid:
        grid_h, grid_w = grid_hw
        if grid_h > 1 and grid_w > 1:
            draw = ImageDraw.Draw(image)
            for row in range(1, grid_h):
                y = round(row * height / grid_h)
                draw.line((0, y, width, y), fill=(255, 255, 255), width=1)
            for col in range(1, grid_w):
                x = round(col * width / grid_w)
                draw.line((x, 0, x, height), fill=(255, 255, 255), width=1)
    return image


class ActionAttentionHeatmapTracer:
    """Collect action-query attention to FastWAM video tokens and render heatmaps.

    The tracer records the mixed self-attention used by FastWAM's WAN2.2 MoT action
    branch. For each selected denoising step and layer it stores a reduced map:
    action queries -> cached first-frame video keys.
    """

    def __init__(
        self,
        output_dir: str | Path,
        *,
        input_image: Any = None,
        num_layers: Optional[int] = None,
        num_inference_steps: Optional[int] = None,
        layers: Any = "last",
        denoise_steps: Any = "last",
        head: Any = "mean",
        action_token: Any = "mean",
        alpha: float = 0.55,
        cmap: str = "jet",
        normalization: str = "percentile",
        draw_grid: bool = False,
        save_raw_tensors: bool = False,
        save_per_record: bool = True,
        save_aggregate: bool = True,
        camera_regions: Optional[list[dict[str, Any]]] = None,
        metadata: Optional[dict[str, Any]] = None,
    ):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.raw_image = _image_to_uint8_rgb(input_image) if input_image is not None else None
        self.num_layers = None if num_layers is None else int(num_layers)
        self.num_inference_steps = None if num_inference_steps is None else int(num_inference_steps)
        self.selected_layers = _as_index_set(layers, count=self.num_layers)
        self.selected_denoise_steps = _as_index_set(
            denoise_steps,
            count=self.num_inference_steps,
        )
        self.head = head
        self.action_token = action_token
        self.alpha = float(alpha)
        self.cmap = str(cmap)
        self.normalization = str(normalization)
        self.draw_grid = bool(draw_grid)
        self.save_raw_tensors = bool(save_raw_tensors)
        self.save_per_record = bool(save_per_record)
        self.save_aggregate = bool(save_aggregate)
        self.camera_regions = camera_regions or []
        self.metadata = metadata or {}

        self.current_step = 0
        self.current_timestep: Optional[float] = None
        self.video_seq_len: Optional[int] = None
        self.video_grid_size: Optional[tuple[int, int, int]] = None
        self.records: list[dict[str, Any]] = []

    def set_input_image(self, image: Any) -> None:
        self.raw_image = _image_to_uint8_rgb(image)

    def set_video_metadata(
        self,
        *,
        grid_size: Optional[tuple[int, int, int]] = None,
        video_seq_len: Optional[int] = None,
        tokens_per_frame: Optional[int] = None,
    ) -> None:
        if grid_size is not None:
            self.video_grid_size = tuple(int(x) for x in grid_size)
        if video_seq_len is not None:
            self.video_seq_len = int(video_seq_len)
        if tokens_per_frame is not None:
            self.metadata["tokens_per_frame"] = int(tokens_per_frame)

    def start_denoise_step(self, step_idx: int, timestep: Optional[float] = None) -> None:
        self.current_step = int(step_idx)
        self.current_timestep = None if timestep is None else float(timestep)

    def finish_denoise_step(self) -> None:
        return

    def _selected(self, layer_idx: int) -> bool:
        if self.selected_denoise_steps is not None and self.current_step not in self.selected_denoise_steps:
            return False
        if self.selected_layers is not None and int(layer_idx) not in self.selected_layers:
            return False
        return True

    @staticmethod
    def _select_indices(selector: Any, length: int, dim_name: str) -> Optional[torch.Tensor]:
        if isinstance(selector, str):
            key = selector.strip().lower()
            if key in {"mean", "avg", "average", "all"}:
                return None
            if key == "first":
                selector = 0
            elif key == "last":
                selector = length - 1
        if isinstance(selector, (int, np.integer)):
            idx = int(selector)
            if idx < 0:
                idx = length + idx
            if idx < 0 or idx >= length:
                raise IndexError(f"{dim_name} index {idx} is outside [0, {length}).")
            return torch.tensor([idx], dtype=torch.long)
        if isinstance(selector, Iterable):
            indices = []
            for value in selector:
                idx = int(value)
                if idx < 0:
                    idx = length + idx
                if idx < 0 or idx >= length:
                    raise IndexError(f"{dim_name} index {idx} is outside [0, {length}).")
                indices.append(idx)
            if not indices:
                raise ValueError(f"{dim_name} selector cannot be empty.")
            return torch.tensor(indices, dtype=torch.long)
        raise TypeError(f"Unsupported {dim_name} selector type: {type(selector)}")

    def _reduce_video_attention(self, video_probs: torch.Tensor) -> torch.Tensor:
        """Reduce [B, H, action_seq, video_seq] to [video_seq]."""
        if video_probs.ndim != 4:
            raise ValueError(f"`video_probs` must be [B,H,Q,Sv], got {tuple(video_probs.shape)}")
        _, num_heads, action_seq_len, _ = video_probs.shape

        head_indices = self._select_indices(self.head, num_heads, "head")
        if head_indices is not None:
            video_probs = video_probs.index_select(1, head_indices.to(video_probs.device))

        action_indices = self._select_indices(self.action_token, action_seq_len, "action_token")
        if action_indices is not None:
            video_probs = video_probs.index_select(2, action_indices.to(video_probs.device))

        return video_probs.mean(dim=(0, 1, 2))

    @staticmethod
    def _attention_probs(
        q: torch.Tensor,
        k: torch.Tensor,
        *,
        num_heads: int,
        attn_head_dim: Optional[int],
        attention_mask: Optional[torch.Tensor],
    ) -> torch.Tensor:
        if q.ndim != 3 or k.ndim != 3:
            raise ValueError(f"`q` and `k` must be [B,S,H*D], got {tuple(q.shape)} and {tuple(k.shape)}")
        if q.shape[0] != k.shape[0]:
            raise ValueError(f"Batch mismatch between q and k: {q.shape[0]} vs {k.shape[0]}")
        num_heads = int(num_heads)
        head_dim = int(attn_head_dim or (q.shape[-1] // num_heads))
        if q.shape[-1] != num_heads * head_dim or k.shape[-1] != num_heads * head_dim:
            raise ValueError(
                "q/k hidden size must equal num_heads * attn_head_dim, "
                f"got q={q.shape[-1]}, k={k.shape[-1]}, heads={num_heads}, head_dim={head_dim}."
            )

        bsz, q_len, _ = q.shape
        k_len = int(k.shape[1])
        qh = q.reshape(bsz, q_len, num_heads, head_dim).permute(0, 2, 1, 3).float()
        kh = k.reshape(bsz, k_len, num_heads, head_dim).permute(0, 2, 1, 3).float()
        scores = torch.matmul(qh, kh.transpose(-2, -1)) * (head_dim ** -0.5)

        if attention_mask is not None:
            mask = attention_mask.to(device=scores.device, dtype=torch.bool)
            if mask.ndim == 2:
                mask = mask.view(1, 1, mask.shape[0], mask.shape[1])
            elif mask.ndim == 3:
                mask = mask.unsqueeze(1)
            elif mask.ndim != 4:
                raise ValueError(f"Unsupported attention mask shape: {tuple(mask.shape)}")
            scores = scores.masked_fill(~mask, torch.finfo(scores.dtype).min)

        return torch.softmax(scores, dim=-1)

    def _vector_to_grid(self, vector: np.ndarray) -> tuple[np.ndarray, tuple[int, int]]:
        if self.video_grid_size is None:
            seq_len = int(vector.shape[0])
            side = int(round(math.sqrt(seq_len)))
            if side * side == seq_len:
                return vector.reshape(side, side), (side, side)
            return vector.reshape(1, seq_len), (1, seq_len)

        frames, grid_h, grid_w = self.video_grid_size
        expected = frames * grid_h * grid_w
        if int(vector.shape[0]) != expected:
            raise ValueError(
                "Video attention length does not match grid size: "
                f"len={vector.shape[0]} grid={self.video_grid_size} expected={expected}."
            )
        values = vector.reshape(frames, grid_h, grid_w)
        if frames == 1:
            return values[0], (grid_h, grid_w)
        return values.mean(axis=0), (grid_h, grid_w)

    def record_action_mixed_attention(
        self,
        *,
        layer_idx: int,
        q: torch.Tensor,
        k: torch.Tensor,
        attention_mask: Optional[torch.Tensor],
        video_seq_len: int,
        action_seq_len: int,
        num_heads: int,
        attn_head_dim: Optional[int] = None,
    ) -> None:
        if not self._selected(int(layer_idx)):
            return

        probs = self._attention_probs(
            q=q,
            k=k,
            num_heads=num_heads,
            attn_head_dim=attn_head_dim,
            attention_mask=attention_mask,
        )
        video_seq_len = int(video_seq_len)
        action_seq_len = int(action_seq_len)
        if probs.shape[2] != action_seq_len:
            raise ValueError(
                f"Action query length mismatch: probs={probs.shape[2]} action_seq_len={action_seq_len}."
            )
        if probs.shape[-1] < video_seq_len:
            raise ValueError(
                f"Attention key length {probs.shape[-1]} is smaller than video_seq_len={video_seq_len}."
            )

        video_probs = probs[..., :video_seq_len]
        video_mass = float(video_probs.sum(dim=-1).mean().detach().cpu().item())
        vector = self._reduce_video_attention(video_probs).detach().to(device="cpu", dtype=torch.float32).numpy()
        grid, grid_hw = self._vector_to_grid(vector)
        record = {
            "denoise_step": int(self.current_step),
            "timestep": self.current_timestep,
            "layer_idx": int(layer_idx),
            "video_attention_mass": video_mass,
            "grid_hw": tuple(int(x) for x in grid_hw),
            "map": np.asarray(grid, dtype=np.float32),
        }
        self.records.append(record)

    def _base_image(self) -> np.ndarray:
        if self.raw_image is not None:
            return self.raw_image
        if self.video_grid_size is not None:
            _, h, w = self.video_grid_size
            return _image_to_uint8_rgb(None, fallback_size=(w * 16, h * 16))
        return _image_to_uint8_rgb(None)

    def _save_overlay(self, attn_map: np.ndarray, filename: str, grid_hw: tuple[int, int]) -> str:
        raw = self._base_image()
        normalized = _normalize_map(attn_map, self.normalization)
        overlay = _overlay_heatmap(
            raw,
            normalized,
            alpha=self.alpha,
            cmap=self.cmap,
            draw_grid=self.draw_grid,
            grid_hw=grid_hw,
        )
        path = self.output_dir / filename
        overlay.save(path)

        for region in self.camera_regions:
            try:
                x0 = int(region["x0"])
                y0 = int(region["y0"])
                x1 = int(region["x1"])
                y1 = int(region["y1"])
                name = str(region.get("name", "camera")).replace("/", "_")
            except Exception:
                continue
            crop_path = self.output_dir / f"{Path(filename).stem}_{name}{Path(filename).suffix}"
            overlay.crop((x0, y0, x1, y1)).save(crop_path)
        return str(path)

    def finalize(self) -> dict[str, Any]:
        raw = self._base_image()
        Image.fromarray(raw).save(self.output_dir / "raw_input.png")

        manifest: dict[str, Any] = {
            "output_dir": str(self.output_dir),
            "num_records": len(self.records),
            "metadata": self.metadata,
            "records": [],
            "aggregates": {},
        }
        if len(self.records) == 0:
            with open(self.output_dir / "manifest.json", "w", encoding="utf-8") as f:
                json.dump(manifest, f, indent=2, default=_to_python)
            return manifest

        maps = []
        for record_idx, record in enumerate(self.records):
            attn_map = record["map"]
            maps.append(attn_map)
            entry = {
                "record_idx": record_idx,
                "denoise_step": record["denoise_step"],
                "timestep": record["timestep"],
                "layer_idx": record["layer_idx"],
                "video_attention_mass": record["video_attention_mass"],
                "grid_hw": record["grid_hw"],
                "map_min": float(np.min(attn_map)),
                "map_max": float(np.max(attn_map)),
                "map_mean": float(np.mean(attn_map)),
            }
            if self.save_per_record:
                filename = (
                    f"step{record['denoise_step']:03d}_"
                    f"layer{record['layer_idx']:02d}_heatmap.png"
                )
                entry["path"] = self._save_overlay(attn_map, filename, tuple(record["grid_hw"]))
            manifest["records"].append(entry)

        if self.save_aggregate:
            by_step: dict[int, list[np.ndarray]] = defaultdict(list)
            by_layer: dict[int, list[np.ndarray]] = defaultdict(list)
            for record in self.records:
                by_step[int(record["denoise_step"])].append(record["map"])
                by_layer[int(record["layer_idx"])].append(record["map"])

            def save_group(group_name: str, group_maps: list[np.ndarray], grid_hw: tuple[int, int]) -> str:
                group_map = np.mean(np.stack(group_maps, axis=0), axis=0)
                return self._save_overlay(group_map, f"{group_name}_heatmap.png", grid_hw)

            grid_hw = tuple(self.records[0]["grid_hw"])
            manifest["aggregates"]["all"] = save_group("aggregate_all", maps, grid_hw)
            manifest["aggregates"]["by_step"] = {
                str(step): save_group(f"aggregate_step{step:03d}", group_maps, grid_hw)
                for step, group_maps in sorted(by_step.items())
            }
            manifest["aggregates"]["by_layer"] = {
                str(layer): save_group(f"aggregate_layer{layer:02d}", group_maps, grid_hw)
                for layer, group_maps in sorted(by_layer.items())
            }

        if self.save_raw_tensors:
            np.savez_compressed(
                self.output_dir / "attention_maps.npz",
                maps=np.stack(maps, axis=0),
                denoise_steps=np.asarray([r["denoise_step"] for r in self.records], dtype=np.int64),
                layer_indices=np.asarray([r["layer_idx"] for r in self.records], dtype=np.int64),
                video_attention_mass=np.asarray(
                    [r["video_attention_mass"] for r in self.records],
                    dtype=np.float32,
                ),
            )

        with open(self.output_dir / "manifest.json", "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2, default=_to_python)
        return manifest
