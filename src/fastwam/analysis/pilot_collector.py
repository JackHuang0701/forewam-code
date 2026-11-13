"""Checkpoint-backed pilot collection for the WAN2.1 frozen-feature study."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch

from .artifacts import build_manifest, imported_source_contract
from .feature_probe import VideoFeatureProbe
from .semantics_gate import compare_feature_trees, evaluate_semantics_gate


REQUIRED_PAYLOAD_KEYS = {
    "substrate_latents",
    "oracle_latents",
    "noise",
    "context",
    "context_mask",
    "action_seq_len",
}


def load_sample_manifest(path: Path, *, max_samples: int | None = None) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"Invalid sample manifest JSONL at {path}:{line_number}: {error}") from error
            validate_sample_record(row, line_number=line_number)
            records.append(row)
            if max_samples is not None and len(records) >= int(max_samples):
                break
    if not records:
        raise ValueError(f"Sample manifest is empty: {path}")
    return records


def validate_sample_record(row: Mapping[str, Any], *, line_number: int = 0) -> None:
    prefix = f"sample manifest line {line_number}: " if line_number else "sample manifest: "
    for key in ("sample_id", "payload"):
        if not row.get(key):
            raise ValueError(f"{prefix}missing {key!r}.")
    for key in (
        "task_id",
        "base_state_id",
        "transition_id",
        "background_id",
        "seed",
        "split",
        "transition_descriptor",
    ):
        if key not in row:
            raise ValueError(f"{prefix}missing metadata field {key!r}.")
    payload_path = Path(str(row["payload"]))
    if not payload_path.is_file():
        raise FileNotFoundError(payload_path)


def _load_payload(path: Path) -> dict[str, Any]:
    try:
        payload = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        payload = torch.load(path, map_location="cpu")
    if not isinstance(payload, Mapping):
        raise ValueError(f"Pilot payload must be a mapping: {path}")
    missing = sorted(REQUIRED_PAYLOAD_KEYS - set(payload))
    if missing:
        raise ValueError(f"Pilot payload {path} is missing keys: {missing}")
    return dict(payload)


def _batched(value: Any, *, name: str) -> torch.Tensor:
    tensor = value if isinstance(value, torch.Tensor) else torch.as_tensor(value)
    if name in {"context", "context_mask"} and tensor.ndim == 1:
        tensor = tensor.unsqueeze(0)
    if name == "context" and tensor.ndim == 2:
        tensor = tensor.unsqueeze(0)
    if name in {"substrate_latents", "oracle_latents", "noise"} and tensor.ndim == 4:
        tensor = tensor.unsqueeze(0)
    return tensor.contiguous()


def _feature_tree(probe: VideoFeatureProbe) -> dict[str, np.ndarray]:
    tree: dict[str, np.ndarray] = {}
    for (layer, feature, group), record in sorted(probe.records.items()):
        sketch = record.get("sketch")
        if sketch is None:
            sketch = record.get("token_pooled")
        if sketch is None:
            continue
        array = sketch.detach().cpu().numpy()
        tree[f"layer_{layer:02d}/{feature}/{group}"] = np.asarray(array)
    if not tree:
        raise RuntimeError("Probe produced no pooled/sketch feature records.")
    return tree


def _run_probe(
    model: Any,
    payload: Mapping[str, Any],
    *,
    latents: torch.Tensor,
    path: str,
    sigma: float,
    probe_seed: int,
    sketch_dim: int,
) -> tuple[VideoFeatureProbe, dict[str, Any]]:
    context = _batched(payload["context"], name="context")
    context_mask = _batched(payload["context_mask"], name="context_mask")
    probe = VideoFeatureProbe(
        layers=None,
        features=("hidden", "k", "v"),
        token_groups=("C", "D", "F"),
        token_pool=True,
        frame_pool=False,
        sketch_dim=sketch_dim,
        preserve_slots=False,
        seed=probe_seed,
    )
    result = model.prefill_video_analysis_cache(
        latents_video=_batched(latents, name="substrate_latents"),
        action_seq_len=int(payload["action_seq_len"]),
        context=context,
        context_mask=context_mask,
        sigma=float(sigma),
        path=path,
        probe=probe,
    )
    return probe, result


def _oracle_latents(model: Any, payload: Mapping[str, Any], *, sigma: float) -> torch.Tensor:
    direct_key = "oracle_noised_latents" if float(sigma) != 1.0 else "oracle_sigma_one_latents"
    if direct_key in payload:
        return _batched(payload[direct_key], name="oracle_latents")
    return model.build_analysis_noised_video_latents(
        _batched(payload["oracle_latents"], name="oracle_latents"),
        _batched(payload["noise"], name="noise"),
        sigma=float(sigma),
        preserve_current=True,
    )


def _metadata_row(row: Mapping[str, Any]) -> dict[str, Any]:
    result = {key: value for key, value in row.items() if key != "payload"}
    descriptor = result.get("transition_descriptor")
    if descriptor is None:
        raise ValueError(f"Sample {row['sample_id']!r} lacks transition_descriptor.")
    result["transition_descriptor"] = list(descriptor)
    result["is_demonstrated"] = bool(result.get("is_demonstrated", int(row["transition_id"]) == 0))
    return result


def _write_feature_cells(
    run_dir: Path,
    values_by_cell: Mapping[str, list[tuple[str, np.ndarray]]],
    cell_metadata: Mapping[str, Mapping[str, Any]],
) -> list[dict[str, Any]]:
    cell_dir = run_dir / "feature_cells"
    cell_dir.mkdir(parents=True, exist_ok=True)
    index: list[dict[str, Any]] = []
    for cell_id, values in sorted(values_by_cell.items()):
        sample_ids = np.asarray([item[0] for item in values], dtype=str)
        arrays = np.asarray([item[1].reshape(-1) for item in values], dtype=np.float32)
        relative = Path("feature_cells") / f"{cell_id}.npz"
        np.savez_compressed(run_dir / relative, sample_ids=sample_ids, values=arrays)
        index.append({"cell_id": cell_id, "file": str(relative), **dict(cell_metadata[cell_id])})
    (run_dir / "feature_index.jsonl").write_text(
        "".join(json.dumps(item, sort_keys=True) + "\n" for item in index),
        encoding="utf-8",
    )
    return index


def _compose_model(repo_root: Path, config_path: Path, *, device: str, dtype_name: str) -> tuple[Any, Any]:
    from hydra import compose, initialize_config_dir
    from hydra.utils import instantiate
    from omegaconf import OmegaConf

    config_path = Path(config_path).resolve()
    config_root = (Path(repo_root).resolve() / "configs").resolve()
    relative = config_path.relative_to(config_root).with_suffix("")
    with initialize_config_dir(config_dir=str(config_root), version_base="1.3"):
        if relative.parts[0] == "task":
            cfg = compose(config_name="train", overrides=[f"task={'/'.join(relative.parts[1:])}"])
        else:
            cfg = compose(config_name=str(relative))
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[dtype_name]
    model = instantiate(cfg.model, model_dtype=dtype, device=device)
    return model, cfg


def collect_pilot(
    *,
    repo_root: Path,
    checkpoint_path: Path,
    hydra_config_path: Path,
    dataset_stats_path: Path,
    sample_manifest_path: Path,
    run_dir: Path,
    device: str = "cuda",
    dtype_name: str = "bf16",
    sigmas: Sequence[float] = (1.0,),
    sketch_dim: int = 128,
    max_samples: int | None = None,
) -> Path:
    """Load a checkpoint and collect bounded features from an explicit sample manifest."""
    from omegaconf import OmegaConf

    checkpoint_path = Path(checkpoint_path).resolve()
    hydra_config_path = Path(hydra_config_path).resolve()
    dataset_stats_path = Path(dataset_stats_path).resolve()
    run_dir = Path(run_dir).resolve()
    sigmas = tuple(float(sigma) for sigma in sigmas)
    if not any(abs(sigma - 1.0) <= 1e-8 for sigma in sigmas):
        raise ValueError("collect-pilot requires sigma=1.0 for the deployment/oracle G0 comparison.")
    if run_dir.exists() and any(run_dir.iterdir()):
        raise FileExistsError(f"Pilot run directory must be empty: {run_dir}")
    run_dir.mkdir(parents=True, exist_ok=True)
    json.loads(dataset_stats_path.read_text(encoding="utf-8"))
    records = load_sample_manifest(sample_manifest_path, max_samples=max_samples)

    model, cfg = _compose_model(repo_root, hydra_config_path, device=device, dtype_name=dtype_name)
    from .artifacts import validate_wan21_checkpoint_contract

    config_payload = OmegaConf.to_container(cfg, resolve=True)
    slot_order = str(
        config_payload.get("model", {}).get("registers", {}).get("slot_order", "CRDF")
    )
    checkpoint_contract = validate_wan21_checkpoint_contract(
        config_payload,
        allow_crfd_registers=slot_order == "CRFD",
    )
    model.load_checkpoint(str(checkpoint_path))
    model = model.to(device).eval()

    values_by_cell: dict[str, list[tuple[str, np.ndarray]]] = defaultdict(list)
    cell_metadata: dict[str, dict[str, Any]] = {}
    metadata_rows = [_metadata_row(row) for row in records]
    deployed_trees: dict[str, dict[str, np.ndarray]] = {}
    current_trees: dict[str, dict[str, np.ndarray]] = {}
    oracle_sigma_one_trees: dict[str, dict[str, np.ndarray]] = {}
    substrate_sigma_one_trees: dict[str, dict[str, np.ndarray]] = {}
    layout_by_sample: dict[str, Mapping[str, Any]] = {}

    for row in records:
        payload = _load_payload(Path(str(row["payload"])))
        sample_id = str(row["sample_id"])
        with torch.inference_mode():
            substrate = _batched(payload["substrate_latents"], name="substrate_latents")
            substrate_probe, _ = _run_probe(
                model,
                payload,
                latents=substrate,
                path="Fsub-deploy",
                sigma=1.0,
                probe_seed=0,
                sketch_dim=sketch_dim,
            )
            deployed_trees[sample_id] = _feature_tree(substrate_probe)
            substrate_sigma_one_trees[sample_id] = deployed_trees[sample_id]
            layout_by_sample[sample_id] = substrate_probe.metadata["register_layout"]

            for sigma in sigmas:
                if float(sigma) != 1.0:
                    diagnostic_probe, _ = _run_probe(
                        model,
                        payload,
                        latents=substrate,
                        path="Fsub-denoise-diagnostic",
                        sigma=float(sigma),
                        probe_seed=0,
                        sketch_dim=sketch_dim,
                    )
                    _record_probe_cells(
                        values_by_cell,
                        cell_metadata,
                        sample_id,
                        diagnostic_probe,
                    )
                oracle = _oracle_latents(model, payload, sigma=float(sigma))
                oracle_probe, _ = _run_probe(
                    model,
                    payload,
                    latents=oracle,
                    path="Fgt-oracle",
                    sigma=float(sigma),
                    probe_seed=0,
                    sketch_dim=sketch_dim,
                )
                if float(sigma) == 1.0:
                    oracle_sigma_one_trees[sample_id] = _feature_tree(oracle_probe)
                _record_probe_cells(values_by_cell, cell_metadata, sample_id, oracle_probe)
            _record_probe_cells(values_by_cell, cell_metadata, sample_id, substrate_probe)

            if "substrate_latents_alt" in payload:
                alt_probe, _ = _run_probe(
                    model,
                    payload,
                    latents=_batched(payload["substrate_latents_alt"], name="substrate_latents"),
                    path="Fsub-deploy",
                    sigma=1.0,
                    probe_seed=0,
                    sketch_dim=sketch_dim,
                )
                deployed_trees[f"{sample_id}::alt"] = _feature_tree(alt_probe)
            if "oracle_latents_alt" in payload:
                alt_payload = dict(payload)
                alt_payload["oracle_latents"] = payload["oracle_latents_alt"]
                alt_probe, _ = _run_probe(
                    model,
                    alt_payload,
                    latents=_oracle_latents(model, alt_payload, sigma=1.0),
                    path="Fgt-oracle",
                    sigma=1.0,
                    probe_seed=0,
                    sketch_dim=sketch_dim,
                )
                current_trees[f"{sample_id}::alt"] = {
                    key: value for key, value in _feature_tree(alt_probe).items() if key.endswith("/C")
                }
            current_trees[sample_id] = {
                key: value for key, value in oracle_sigma_one_trees.get(sample_id, {}).items() if key.endswith("/C")
            }

    if not oracle_sigma_one_trees:
        raise RuntimeError("Pilot manifest did not produce Fgt-oracle sigma=1.0 features.")
    semantics = _evaluate_pilot_semantics(
        records,
        deployed_trees=deployed_trees,
        current_trees=current_trees,
        substrate_sigma_one_trees=substrate_sigma_one_trees,
        oracle_sigma_one_trees=oracle_sigma_one_trees,
        layout_by_sample=layout_by_sample,
    )
    (run_dir / "semantics_gate.json").write_text(json.dumps(semantics, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    try:
        import pandas as pd
    except ImportError as error:
        raise RuntimeError("collect-pilot requires pandas and pyarrow to write matched_grid.parquet.") from error
    pd.DataFrame(metadata_rows).to_parquet(run_dir / "matched_grid.parquet", index=False)
    index = _write_feature_cells(run_dir, values_by_cell, cell_metadata)
    model_metadata = {
        "checkpoint_contract": checkpoint_contract,
        "device": str(device),
        "dtype": str(getattr(model, "torch_dtype", dtype_name)),
        "num_samples": len(records),
        "sigmas": [float(sigma) for sigma in sigmas],
        "feature_cells": len(index),
        "sample_manifest": str(Path(sample_manifest_path).resolve()),
        "dataset_stats": str(dataset_stats_path),
    }
    (run_dir / "model_metadata.json").write_text(json.dumps(model_metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    source_contract = imported_source_contract(
        {
            "FastWAM.prefill_video_analysis_cache": model.prefill_video_analysis_cache,
            "FastWAM.build_analysis_noised_video_latents": model.build_analysis_noised_video_latents,
        }
    )
    (run_dir / "source_contract.json").write_text(
        json.dumps(source_contract, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    storage = {"stage_a_bytes": sum(path.stat().st_size for path in run_dir.rglob("*.npz")), "stage_b_bytes": 0}
    manifest = build_manifest(
        run_id=run_dir.name,
        repo_root=repo_root,
        checkpoint_path=checkpoint_path,
        hydra_config_path=hydra_config_path,
        dataset_stats_path=dataset_stats_path,
        source_contract=source_contract,
        model_metadata=model_metadata,
        storage_preflight=storage,
        cli_arguments={"command": "collect-pilot", "sample_count": len(records)},
    )
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return run_dir


def _record_probe_cells(
    values_by_cell: dict[str, list[tuple[str, np.ndarray]]],
    cell_metadata: dict[str, dict[str, Any]],
    sample_id: str,
    probe: VideoFeatureProbe,
) -> None:
    for (layer, feature, group), record in probe.records.items():
        value = record.get("sketch")
        if value is None:
            value = record.get("token_pooled")
        if value is None:
            continue
        cell_id = f"{probe.metadata['path']}_s{probe.metadata['sigma']:g}_l{layer:02d}_{feature}_{group}_sketch"
        values_by_cell[cell_id].append((sample_id, value.detach().cpu().numpy().reshape(-1)))
        cell_metadata[cell_id] = {
            "path": probe.metadata["path"],
            "sigma": float(probe.metadata["sigma"]),
            "layer": int(layer),
            "feature_type": str(feature),
            "token_group": str(group),
        }


def _evaluate_pilot_semantics(
    records: Sequence[Mapping[str, Any]],
    *,
    deployed_trees: Mapping[str, Mapping[str, np.ndarray]],
    current_trees: Mapping[str, Mapping[str, np.ndarray]],
    substrate_sigma_one_trees: Mapping[str, Mapping[str, np.ndarray]],
    oracle_sigma_one_trees: Mapping[str, Mapping[str, np.ndarray]],
    layout_by_sample: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    first = str(records[0]["sample_id"])
    alt = f"{first}::alt"
    if alt not in deployed_trees or alt not in current_trees:
        return {"status": "failed", "reason": "pilot payload must include substrate_latents_alt and oracle_latents_alt for G0 replacement checks."}
    seed_groups: dict[tuple[Any, Any, Any, Any], dict[Any, str]] = defaultdict(dict)
    for row in records:
        seed_groups[(row["task_id"], row["base_state_id"], row["transition_id"], row["background_id"])][row["seed"]] = str(row["sample_id"])
    deployed_by_seed = next((list(ids.values()) for ids in seed_groups.values() if len(ids) >= 2), [])
    if len(deployed_by_seed) < 2:
        return {"status": "failed", "reason": "pilot requires two seeds for the same task/state/transition/background."}
    status = evaluate_semantics_gate(
        deployed_with_future_a=deployed_trees[first],
        deployed_with_future_b=deployed_trees[alt],
        substrate_sigma_one=substrate_sigma_one_trees[first],
        oracle_sigma_one=oracle_sigma_one_trees[first],
        current_by_future=[current_trees[first], current_trees[alt]],
        deployed_by_seed={index: deployed_trees[sample_id] for index, sample_id in enumerate(deployed_by_seed[:2])},
        register_layout=layout_by_sample[first],
        expect_empty_d=int(layout_by_sample[first].get("d_len", 0)) == 0,
        atol=5e-4,
        rtol=1e-5,
        fail_fast=False,
    )
    status["numerical_equivalence_policy"] = {
        "atol": 5e-4,
        "rtol": 1e-5,
        "bitwise_results_retained": True,
        "reason": "BF16 accelerator attention kernels are not bitwise deterministic across repeated forwards.",
    }
    return status
