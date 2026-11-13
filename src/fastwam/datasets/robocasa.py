"""Cosmos Policy success-only HDF5 data and shared train/eval preprocessing."""

from __future__ import annotations

import bisect
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np
import torch
import torch.nn.functional as F


DEFAULT_PROMPT = "A video recorded from a robot's point of view executing the following instruction: {task}"
CAMERAS = ("robot0_agentview_left", "robot0_agentview_right", "robot0_eye_in_hand")
TASK_MAX_STEPS = {
    "PnPCounterToCab": 500, "PnPCabToCounter": 500,
    "PnPCounterToSink": 700, "PnPSinkToCounter": 500,
    "PnPCounterToMicrowave": 600, "PnPMicrowaveToCounter": 500,
    "PnPCounterToStove": 500, "PnPStoveToCounter": 500,
    "OpenSingleDoor": 500, "CloseSingleDoor": 500,
    "OpenDoubleDoor": 1000, "CloseDoubleDoor": 700,
    "OpenDrawer": 500, "CloseDrawer": 500,
    "TurnOnStove": 500, "TurnOffStove": 500,
    "TurnOnSinkFaucet": 500, "TurnOffSinkFaucet": 500, "TurnSinkSpout": 500,
    "CoffeeSetupMug": 600, "CoffeeServeMug": 600, "CoffeePressButton": 300,
    "TurnOnMicrowave": 500, "TurnOffMicrowave": 500,
}


def prepare_metadata(dataset_root, output_path, expected_tasks=24):
    """Audit all successful demonstrations; fit normalization on this exact set."""
    output = Path(output_path)
    prompt_file = output.with_suffix(".tasks.jsonl")
    for target in (output, prompt_file):
        if target.exists():
            raise FileExistsError(target)
    root = Path(dataset_root).resolve()
    success_dir = root / "success_only"
    files = sorted(success_dir.rglob("*.hdf5"))
    if not files:
        raise FileNotFoundError(f"No success_only HDF5 files under {root}")
    episodes, sources, prompts = [], [], set()
    extrema = {key: [None, None] for key in ("action", "proprio")}
    task_counts = {}
    for path in files:
        task_name = path.parent.parent.name
        if task_name not in TASK_MAX_STEPS:
            raise ValueError(f"Unknown Cosmos Policy RoboCasa task: {task_name}")
        with h5py.File(path, "r") as handle:
            keys = sorted(handle["data"], key=lambda key: int(key.split("_")[-1]))
            for key in keys:
                demo = handle["data"][key]
                actions = np.asarray(demo["actions"], dtype=np.float32)
                proprio = np.asarray(demo["robot_states"], dtype=np.float32)
                if actions.ndim != 2 or actions.shape[1] not in (7, 12):
                    raise ValueError(f"Invalid actions shape at {path}:{key}: {actions.shape}")
                length = len(actions)
                if length < 2 or proprio.shape != (length, 9):
                    raise ValueError(f"Invalid episode length/proprio at {path}:{key}")
                # The base is fixed in this benchmark; verify before dropping its controls.
                if actions.shape[1] == 12 and not np.allclose(
                    actions[:, 7:], [0, 0, 0, 0, -1], atol=1e-5
                ):
                    raise ValueError(f"Non-static mobile-base actions at {path}:{key}")
                for camera in CAMERAS:
                    images = demo["obs"][camera + "_rgb"]
                    if images.shape != (length, 224, 224, 3) or images.dtype != np.uint8:
                        raise ValueError(f"Expected raw uint8 224x224 RGB at {path}:{key}:{camera}")
                if "rewards" not in demo or float(demo["rewards"][-1]) <= 0:
                    raise ValueError(f"Missing terminal success reward at {path}:{key}")
                command = demo.attrs["task_description"]
                command = command.decode("utf-8") if isinstance(command, bytes) else str(command)
                if not command.strip():
                    raise ValueError(f"Empty task description at {path}:{key}")
                prompts.add(command)
                for field, values in (("action", actions[:, :7]), ("proprio", proprio)):
                    if not np.isfinite(values).all():
                        raise ValueError(f"Non-finite {field} at {path}:{key}")
                    low, high = values.min(axis=0), values.max(axis=0)
                    old_low, old_high = extrema[field]
                    extrema[field] = [low if old_low is None else np.minimum(old_low, low),
                                      high if old_high is None else np.maximum(old_high, high)]
                episodes.append(dict(file=path.relative_to(root).as_posix(), demo=key,
                                     length=length, task=task_name, language=command))
                task_counts[task_name] = task_counts.get(task_name, 0) + 1
        sources.append(dict(file=path.relative_to(root).as_posix(), size=path.stat().st_size))
    if len(task_counts) != expected_tasks:
        raise ValueError(f"Expected {expected_tasks} tasks, found {len(task_counts)}: {sorted(task_counts)}")
    metadata = dict(version=1, dataset="nvidia/RoboCasa-Cosmos-Policy", split="success_only",
                    action_dim=7, proprio_dim=9, cameras=list(CAMERAS), sources=sources,
                    task_counts=task_counts, episodes=episodes,
                    stats={key: dict(min=low.tolist(), max=high.tolist())
                           for key, (low, high) in extrema.items()})
    output.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive creation keeps an existing run's normalization and episode selection immutable.
    with output.open("x", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2)
    with prompt_file.open("x", encoding="utf-8") as handle:
        for command in sorted(prompts):
            handle.write(json.dumps({"task": command}, ensure_ascii=False) + "\n")
    return metadata


def load_metadata(path):
    with Path(path).open(encoding="utf-8") as handle:
        metadata = json.load(handle)
    if (metadata.get("version"), metadata.get("split"), metadata.get("action_dim"),
            metadata.get("proprio_dim"), metadata.get("cameras")) != (
            1, "success_only", 7, 9, list(CAMERAS)):
        raise ValueError("Not a FastWAM RoboCasa success-only metadata file")
    return metadata


def normalize(values, stats, inverse=False):
    """FastWAM min/max normalization, including constant dimensions."""
    low = torch.as_tensor(stats["min"], dtype=torch.float32)
    high = torch.as_tensor(stats["max"], dtype=torch.float32)
    span = high - low
    constant = span < 1e-4
    scale = 2.0 / torch.where(constant, torch.full_like(span, 2.0), span)
    offset = torch.where(constant, -low, -1.0 - scale * low)
    if inverse:
        return (values - offset) / scale
    return (values * scale + offset).clamp(-5.0, 5.0)


def prepare_images(images):
    """Upright RGB [camera,T,H,W,3] -> horizontal student + separate left teacher."""
    rgb = torch.as_tensor(np.ascontiguousarray(images))
    if rgb.ndim != 5 or rgb.shape[0] != 3 or rgb.shape[-1] != 3 or rgb.dtype != torch.uint8:
        raise ValueError("Expected three uint8 RGB camera sequences [3,T,H,W,3]")
    rgb = rgb.permute(0, 1, 4, 2, 3).float() / 255.0
    count, time, channels, height, width = rgb.shape
    rgb = F.interpolate(rgb.reshape(count * time, channels, height, width), size=(224, 224),
                        mode="bilinear", align_corners=False, antialias=True)
    rgb = rgb.reshape(count, time, channels, 224, 224) * 2.0 - 1.0
    teacher = rgb[0].permute(1, 0, 2, 3).contiguous()
    student = torch.cat(list(rgb.unbind(0)), dim=-1).permute(1, 0, 2, 3).contiguous()
    return student, teacher


def load_text_context(cache_dir, task, context_len=128, encoder_id="wan21t2v13b"):
    prompt = DEFAULT_PROMPT.format(task=task)
    digest = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
    path = Path(cache_dir) / f"{digest}.t5_len{context_len}.{encoder_id}.pt"
    payload = torch.load(path, map_location="cpu", weights_only=True)
    context, semantic_mask = payload["context"].float(), payload["mask"].bool()
    if context.shape != (context_len, 4096) or semantic_mask.shape != (context_len,):
        raise ValueError(f"Invalid Wan T5 cache shapes at {path}")
    if not torch.isfinite(context).all():
        raise ValueError(f"Non-finite T5 cache at {path}")
    context[~semantic_mask] = 0
    return context, torch.ones_like(semantic_mask), semantic_mask


class RoboCasaVideoDataset(torch.utils.data.Dataset):
    def __init__(self, dataset_dirs, metadata_path, text_embedding_cache_dir,
                 num_frames=33, action_video_freq_ratio=4, context_len=128,
                 text_cache_encoder_id="wan21t2v13b", action_dim=7, proprio_dim=9):
        if len(dataset_dirs) != 1:
            raise ValueError("Provide one RoboCasa-Cosmos-Policy root containing success_only/")
        if (num_frames, action_video_freq_ratio, action_dim, proprio_dim) != (33, 4, 7, 9):
            raise ValueError("RoboCasa Wan2.1 requires 33 source frames, stride 4, 7D action, 9D state")
        self.root = Path(dataset_dirs[0])
        self.metadata = load_metadata(metadata_path)
        self.episodes = self.metadata["episodes"]
        self.ends = np.cumsum([episode["length"] for episode in self.episodes]).tolist()
        self.text_embedding_cache_dir = text_embedding_cache_dir
        self.context_len, self.encoder_id = context_len, text_cache_encoder_id
        for source in self.metadata["sources"]:
            path = self.root / source["file"]
            if path.stat().st_size != source["size"]:
                raise ValueError(f"Dataset changed since metadata preparation: {path}")

    def __len__(self):
        return self.ends[-1]

    def __getitem__(self, index):
        if not 0 <= index < len(self):
            raise IndexError(index)
        episode_idx = bisect.bisect_right(self.ends, index)
        episode = self.episodes[episode_idx]
        start = index - (self.ends[episode_idx - 1] if episode_idx else 0)
        length = episode["length"]
        obs_indices = np.arange(start, start + 33)
        video_indices = np.minimum(obs_indices[::4], length - 1)
        unique, inverse = np.unique(video_indices, return_inverse=True)
        with h5py.File(self.root / episode["file"], "r") as handle:
            demo = handle["data"][episode["demo"]]
            images = np.stack([demo["obs"][camera + "_rgb"][unique][inverse] for camera in CAMERAS])
            actions = np.asarray(demo["actions"][start:min(start + 32, length), :7], dtype=np.float32)
            proprio = np.asarray(demo["robot_states"][start:min(start + 32, length)], dtype=np.float32)
        action_pad = torch.from_numpy(obs_indices[:-1] >= length)
        actions = np.pad(actions, ((0, 32 - len(actions)), (0, 0)), mode="edge")
        actions[action_pad.numpy(), :6] = 0.0
        proprio = np.pad(proprio, ((0, 32 - len(proprio)), (0, 0)), mode="edge")
        video, teacher = prepare_images(images)
        context, mask, semantic_mask = load_text_context(
            self.text_embedding_cache_dir, episode["language"], self.context_len, self.encoder_id)
        return dict(video=video, lawam_teacher_video=teacher,
                    action=normalize(torch.from_numpy(actions), self.metadata["stats"]["action"]),
                    proprio=normalize(torch.from_numpy(proprio), self.metadata["stats"]["proprio"]),
                    context=context, context_mask=mask, semantic_context_mask=semantic_mask,
                    prompt=DEFAULT_PROMPT.format(task=episode["language"]),
                    action_is_pad=action_pad,
                    image_is_pad=torch.from_numpy(obs_indices[::4] >= length),
                    proprio_is_pad=torch.from_numpy(obs_indices >= length))
