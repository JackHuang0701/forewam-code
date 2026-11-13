#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate

from fastwam.teachers.lawam import (
    build_lawam_cache_manifest,
    ensure_lawam_cache_manifest,
    extract_lawam_latent_action,
    load_lawam_cache,
    load_lawam_teacher,
    save_lawam_cache,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Precompute one LaWAM quantized LA target for every WAN2.1 LIBERO "
            "training window. Hydra overrides must match the later training run."
        )
    )
    parser.add_argument("--cache-root", required=True)
    parser.add_argument("--lam-root", required=True)
    parser.add_argument("--lam-checkpoint", required=True)
    parser.add_argument("--lam-yaml", required=True)
    parser.add_argument("--teacher-device", default="cuda")
    parser.add_argument("--teacher-dtype", default="fp32")
    parser.add_argument(
        "--lam-site-packages",
        default=None,
        help="Optional LaWAM environment site-packages path, added after dataset setup.",
    )
    parser.add_argument("--teacher-input-mode", default="image_only", choices=("image_only",))
    parser.add_argument(
        "--teacher-camera-key",
        default=None,
        help="Camera key in data.shape_meta.images used for the image-only teacher.",
    )
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--shard-rank", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_args()

    if args.start < 0:
        raise ValueError("--start must be non-negative.")
    if args.limit is not None and args.limit <= 0:
        raise ValueError("--limit must be positive.")
    if args.batch_size <= 0:
        raise ValueError("--batch-size must be positive.")
    if args.num_shards <= 0 or not 0 <= args.shard_rank < args.num_shards:
        raise ValueError("Require 0 <= --shard-rank < --num-shards.")

    repo_root = Path(__file__).resolve().parents[1]
    with initialize_config_dir(version_base="1.3", config_dir=str(repo_root / "configs")):
        cfg = compose(config_name="forewam", overrides=args.overrides)

    data_cfg = cfg.data.train
    if str(cfg.model.model_id) != "Wan-AI/Wan2.1-T2V-1.3B":
        raise ValueError(
            "This extractor is for the WAN2.1 training contract; "
            f"got model.model_id={cfg.model.model_id!s}."
        )

    data_cfg.lawam_cache_mode = "identity_only"
    data_cfg.lawam_offline_cache = None
    data_cfg.return_lawam_teacher_video = True
    teacher_camera_key = args.teacher_camera_key
    if teacher_camera_key is None:
        teacher_camera_key = str(data_cfg.get("lawam_main_camera_key", "image"))
    data_cfg.lawam_main_camera_key = teacher_camera_key
    data_cfg.lawam_teacher_input_mode = args.teacher_input_mode
    dataset = instantiate(data_cfg)
    if args.lam_site_packages:
        lam_site_packages = str(Path(args.lam_site_packages).expanduser().resolve())
        if lam_site_packages not in sys.path:
            sys.path.insert(0, lam_site_packages)
        # FastWAM imports its own Transformers stack while composing the
        # dataset config.  LaWAM may require a different stack, so remove
        # only those cached modules before importing the teacher.
        for module_name in list(sys.modules):
            if module_name == "transformers" or module_name.startswith("transformers."):
                del sys.modules[module_name]
            elif module_name == "huggingface_hub" or module_name.startswith("huggingface_hub."):
                del sys.modules[module_name]
            elif module_name == "lightning" or module_name.startswith("lightning."):
                del sys.modules[module_name]
            elif module_name == "torchmetrics" or module_name.startswith("torchmetrics."):
                del sys.modules[module_name]
            elif module_name == "timm" or module_name.startswith("timm."):
                del sys.modules[module_name]
    teacher = load_lawam_teacher(
        lam_root=args.lam_root,
        checkpoint_path=args.lam_checkpoint,
        yaml_path=args.lam_yaml,
        device=args.teacher_device,
        dtype=args.teacher_dtype,
    )
    manifest = ensure_lawam_cache_manifest(
        args.cache_root,
        build_lawam_cache_manifest(
            checkpoint_path=args.lam_checkpoint,
            yaml_path=args.lam_yaml,
            teacher=teacher,
            latent_dim=32,
            teacher_camera_key=teacher_camera_key,
            teacher_input_mode=args.teacher_input_mode,
            dataset_identity=dataset.lerobot_dataset.dataset_identity,
        ),
    )

    stop = len(dataset) if args.limit is None else min(len(dataset), args.start + args.limit)
    indices = range(args.start + args.shard_rank, stop, args.num_shards)
    if args.verify_only:
        missing = []
        verified = 0
        for index in indices:
            sample = dataset[index]
            identity = sample["lawam_cache_identity"]
            try:
                load_lawam_cache(args.cache_root, identity, manifest=manifest)
                verified += 1
            except FileNotFoundError:
                missing.append(index)
        if missing:
            raise FileNotFoundError(
                f"Missing {len(missing)} LaWAM cache entries; first indices={missing[:20]}."
            )
        print(f"verified={verified} root={Path(args.cache_root).resolve()}")
        return

    cached = 0
    skipped = 0
    pending: list[tuple[int, dict, torch.Tensor]] = []

    def flush_pending() -> int:
        if not pending:
            return 0
        videos = torch.stack([video for _, _, video in pending])
        latents = extract_lawam_latent_action(teacher, videos, latent_dim=32)
        for (_, identity, _), latent in zip(pending, latents):
            save_lawam_cache(
                args.cache_root,
                identity,
                latent,
                manifest=manifest,
                overwrite=args.overwrite,
            )
        count = len(pending)
        pending.clear()
        return count

    for index in indices:
        sample = dataset[index]
        identity = sample.get("lawam_cache_identity")
        if identity is None:
            raise ValueError("Dataset did not return a canonical LaWAM cache identity.")
        if int(identity["sample_idx"]) != int(index):
            raise RuntimeError(
                "Dataset substituted a different transition while extracting LaWAM LA: "
                f"requested={index}, actual={identity['sample_idx']}. Rerun this index "
                "after fixing the underlying data read error."
            )
        if not args.overwrite:
            try:
                load_lawam_cache(args.cache_root, identity, manifest=manifest)
                skipped += 1
                continue
            except FileNotFoundError:
                pass
        video = sample["lawam_teacher_video"]
        if video.ndim != 4 or int(video.shape[0]) != 3 or tuple(video.shape[-2:]) != (224, 224):
            raise ValueError(
                "WAN2.1 LA extraction expects the configured teacher camera at "
                f"[3,T,224,224], got {tuple(video.shape)} at index {index}."
            )
        pending.append((index, identity, video))
        flushed = 0
        if len(pending) >= args.batch_size:
            flushed = flush_pending()
            cached += flushed
        if flushed and cached // 100 > (cached - flushed) // 100:
            print(
                f"cached={cached} requested_index={index} "
                f"episode={identity['episode_index']} frame={identity['frame_index']}"
            )
    cached += flush_pending()
    print(
        f"finished cached={cached} skipped={skipped} range=[{args.start},{stop}) "
        f"shard={args.shard_rank}/{args.num_shards} root={Path(args.cache_root).resolve()}"
    )


if __name__ == "__main__":
    main()
