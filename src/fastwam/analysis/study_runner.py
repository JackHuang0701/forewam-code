"""Offline Stage A runner for pre-collected WAN2.1 frozen feature bundles."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from .artifacts import ArtifactStore, build_manifest, claim_bounded_report
from .atlas import (
    analyze_generic_cell,
    analyze_incremental_probe,
    analyze_oracle_cell,
    analyze_substrate_variance,
    fit_matched_bases,
    incremental_prior_gate,
)
from .matched_grid import audit_matched_grid, transition_descriptor
from .transition_geometry import enforce_stage_budgets, select_candidate_cells


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    records = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if line.strip():
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError as error:
                    raise ValueError(f"Invalid JSONL at {path}:{line_number}: {error}") from error
    return records


def load_metadata(path: Path) -> list[dict[str, Any]]:
    try:
        import pandas as pd
    except ImportError as error:
        raise RuntimeError("Reading the matched-grid Parquet needs project pandas/pyarrow dependencies.") from error
    records = pd.read_parquet(path).to_dict(orient="records")
    for row in records:
        row["transition_descriptor"] = transition_descriptor(row).tolist()
    return records


def _load_cell(index_record: Mapping[str, Any], *, index_root: Path) -> tuple[np.ndarray, np.ndarray]:
    path = (index_root / str(index_record["file"])).resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    with np.load(path, allow_pickle=False) as payload:
        if set(payload.files) < {"sample_ids", "values"}:
            raise ValueError(f"Feature bundle {path} must contain sample_ids and values arrays.")
        sample_ids = np.asarray(payload["sample_ids"]).astype(str)
        values = np.asarray(payload["values"], dtype=np.float64)
    if sample_ids.ndim != 1 or values.ndim != 2 or sample_ids.size != values.shape[0]:
        raise ValueError(f"Malformed feature bundle {path}: ids={sample_ids.shape}, values={values.shape}.")
    if len(set(sample_ids.tolist())) != sample_ids.size:
        raise ValueError(f"Feature bundle {path} contains duplicate sample IDs.")
    return sample_ids, values


def _align_cell(
    index_record: Mapping[str, Any],
    *,
    index_root: Path,
    metadata_by_id: Mapping[str, Mapping[str, Any]],
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    sample_ids, values = _load_cell(index_record, index_root=index_root)
    missing = [sample_id for sample_id in sample_ids if sample_id not in metadata_by_id]
    if missing:
        raise ValueError(f"Cell {index_record['cell_id']!r} has {len(missing)} sample IDs absent from metadata.")
    rows = [dict(metadata_by_id[sample_id]) for sample_id in sample_ids]
    return values, rows


def _split(values: np.ndarray, rows: Sequence[Mapping[str, Any]], split: str) -> tuple[np.ndarray, list[dict[str, Any]]]:
    mask = np.asarray([str(row["split"]) == split for row in rows], dtype=bool)
    if mask.sum() < 2:
        raise ValueError(f"Split {split!r} has only {int(mask.sum())} rows.")
    return values[mask], [dict(row) for row, keep in zip(rows, mask) if keep]


def _subset(
    values: np.ndarray,
    rows: Sequence[Mapping[str, Any]],
    predicate: Any,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    mask = np.asarray([bool(predicate(row)) for row in rows], dtype=bool)
    return values[mask], [dict(row) for row, keep in zip(rows, mask) if keep]


def _expected_by_base(values: np.ndarray, rows: Sequence[Mapping[str, Any]]) -> np.ndarray:
    by_base: dict[tuple[Any, Any], list[int]] = {}
    for index, row in enumerate(rows):
        by_base.setdefault((row["task_id"], row["base_state_id"]), []).append(index)
    result = np.empty_like(values, dtype=np.float64)
    for indices in by_base.values():
        result[indices] = values[indices].mean(axis=0, keepdims=True)
    return result


def _cell_key(record: Mapping[str, Any], *, include_group: bool = True) -> tuple[Any, ...]:
    key = (
        str(record["path"]),
        float(record["sigma"]),
        int(record["layer"]),
        str(record["feature_type"]).lower(),
    )
    return key + (str(record["token_group"]).upper(),) if include_group else key


def validate_feature_index(records: Sequence[Mapping[str, Any]], *, expected_layers: int = 30) -> None:
    required = {"cell_id", "path", "sigma", "layer", "feature_type", "token_group", "file"}
    seen_ids = set()
    for index, record in enumerate(records):
        missing = sorted(required - set(record))
        if missing:
            raise ValueError(f"Feature-index row {index} is missing {missing}.")
        if record["cell_id"] in seen_ids:
            raise ValueError(f"Duplicate feature cell_id {record['cell_id']!r}.")
        seen_ids.add(record["cell_id"])
    layers = {int(record["layer"]) for record in records}
    expected = set(range(int(expected_layers)))
    if layers != expected:
        raise ValueError(f"Stage A must cover layers 0-{expected_layers - 1}; missing={sorted(expected-layers)} extra={sorted(layers-expected)}.")
    paths = {str(record["path"]) for record in records}
    required_paths = {"Fsub-deploy", "Fsub-denoise-diagnostic", "Fgt-oracle"}
    if not required_paths.issubset(paths):
        raise ValueError(f"Stage A index is missing paths {sorted(required_paths - paths)}.")
    for path in required_paths:
        path_layers = {int(record["layer"]) for record in records if str(record["path"]) == path}
        if path_layers != expected:
            raise ValueError(f"Path {path!r} does not cover all layers: missing={sorted(expected-path_layers)}.")


def run_stage_a(
    *,
    run_id: str,
    repo_root: Path,
    checkpoint_path: Path,
    hydra_config_path: Path,
    dataset_stats_path: Path,
    metadata_path: Path,
    feature_index_path: Path,
    semantics_gate_path: Path,
    source_contract: Mapping[str, Any],
    model_metadata: Mapping[str, Any],
    stage_b_estimated_bytes: int,
    output_root: Path,
    bootstrap_iterations: int = 1000,
    permutation_iterations: int = 200,
    seed: int = 0,
) -> Path:
    """Produce validation-only Stage A artifacts and freeze at most 12 candidate cells."""
    semantics_gate = json.loads(Path(semantics_gate_path).read_text(encoding="utf-8"))
    if semantics_gate.get("status") != "passed":
        raise RuntimeError("Stage A refuses to run because the G0 semantics gate is not passed.")
    metadata = load_metadata(metadata_path)
    grid_audit = audit_matched_grid(metadata)
    metadata_by_id = {str(row["sample_id"]): row for row in metadata}
    if len(metadata_by_id) != len(metadata):
        raise ValueError("Matched-grid metadata contains duplicate sample_id values.")
    feature_index = load_jsonl(feature_index_path)
    validate_feature_index(feature_index)
    index_root = Path(feature_index_path).resolve().parent
    stage_a_bytes = sum((index_root / str(record["file"])).stat().st_size for record in feature_index)
    storage_preflight = enforce_stage_budgets(
        stage_a_bytes=stage_a_bytes,
        stage_b_bytes=int(stage_b_estimated_bytes),
    )
    store = ArtifactStore(run_id, output_root=output_root)
    manifest = build_manifest(
        run_id=run_id,
        repo_root=repo_root,
        checkpoint_path=checkpoint_path,
        hydra_config_path=hydra_config_path,
        dataset_stats_path=dataset_stats_path,
        source_contract=source_contract,
        model_metadata=model_metadata,
        storage_preflight=storage_preflight,
    )
    store.write_json("manifest.json", manifest)
    store.write_json("semantics_gate.json", semantics_gate)
    store.write_parquet("matched_grid_audit.parquet", metadata)
    store.write_json("matched_grid_audit_summary.json", grid_audit)

    loaded: dict[str, tuple[np.ndarray, list[dict[str, Any]]]] = {}
    by_key = {_cell_key(record): record for record in feature_index}
    atlas_rows: list[dict[str, Any]] = []
    basis_by_cell: dict[str, dict[str, np.ndarray]] = {}
    for cell_number, record in enumerate(feature_index):
        values, rows = _align_cell(record, index_root=index_root, metadata_by_id=metadata_by_id)
        loaded[str(record["cell_id"])] = (values, rows)
        train_values, train_rows = _split(values, rows, "train")
        validation_values, validation_rows = _split(values, rows, "validation")
        if str(record["path"]) == "Fgt-oracle" and str(record["token_group"]).upper() == "F":
            metrics, arrays = analyze_oracle_cell(
                train_values=train_values,
                train_rows=train_rows,
                eval_values=validation_values,
                eval_rows=validation_rows,
                permutation_iterations=permutation_iterations,
                seed=seed + cell_number,
            )
        else:
            metrics, arrays = analyze_generic_cell(
                train_values=train_values,
                train_rows=train_rows,
                eval_values=validation_values,
                eval_rows=validation_rows,
                permutation_iterations=permutation_iterations,
                seed=seed + cell_number,
            )
        cell_row = {**dict(record), **metrics, "selection_split": "validation"}
        atlas_rows.append(cell_row)
        basis_by_cell[str(record["cell_id"])] = arrays
        np.savez_compressed(store.path(f"svd_bases/{record['cell_id']}.npz"), **arrays)

    incremental_records: list[dict[str, Any]] = []
    variance_records: dict[str, Any] = {}
    atlas_by_id = {str(row["cell_id"]): row for row in atlas_rows}
    oracle_records = [
        record
        for record in feature_index
        if str(record["path"]) == "Fgt-oracle" and str(record["token_group"]).upper() == "F"
    ]
    for f_record in feature_index:
        if str(f_record["path"]) != "Fsub-deploy" or str(f_record["token_group"]).upper() != "F":
            continue
        c_key = (
            "Fsub-deploy",
            float(f_record["sigma"]),
            int(f_record["layer"]),
            str(f_record["feature_type"]).lower(),
            "C",
        )
        c_record = by_key.get(c_key)
        if c_record is None:
            raise ValueError(f"Missing C-only match for deployed cell {f_record['cell_id']!r}.")
        f_values, f_rows = loaded[str(f_record["cell_id"])]
        c_values, c_rows = loaded[str(c_record["cell_id"])]
        _assert_same_samples(f_rows, c_rows, f_record["cell_id"], c_record["cell_id"])
        if not any("is_demonstrated" in row for row in f_rows):
            raise ValueError(
                "Matched metadata must mark the demonstrated transition explicitly; "
                "do not infer it from intervention-family labels."
            )
        demo = lambda row: _as_bool(row["is_demonstrated"])
        c_demo, demo_rows = _subset(c_values, c_rows, demo)
        f_demo, f_demo_rows = _subset(f_values, f_rows, demo)
        _assert_same_samples(demo_rows, f_demo_rows, c_record["cell_id"], f_record["cell_id"])
        descriptor = _expected_by_base(
            np.stack([np.asarray(row["transition_descriptor"], dtype=np.float64) for row in demo_rows]),
            demo_rows,
        )
        result_desc = _run_incremental_split(
            c_demo,
            f_demo,
            descriptor,
            demo_rows,
            bootstrap_iterations=bootstrap_iterations,
            seed=seed,
        )
        result: dict[str, Any] = {
            "cell_id": f_record["cell_id"],
            "target": "expected_transition_descriptor",
            **result_desc,
        }
        oracle_record = _select_alignment_oracle(f_record, oracle_records)
        if oracle_record is not None:
            oracle_values, oracle_rows = loaded[str(oracle_record["cell_id"])]
            oracle_train, oracle_train_rows = _split(oracle_values, oracle_rows, "train")
            transition_basis, background_basis = fit_matched_bases(
                oracle_train,
                oracle_train_rows,
                seed=seed,
            )
            oracle_by_id = {str(row["sample_id"]): value for row, value in zip(oracle_rows, oracle_values)}
            missing = [row["sample_id"] for row in demo_rows if str(row["sample_id"]) not in oracle_by_id]
            if missing:
                raise ValueError(f"Oracle alignment cell is missing {len(missing)} demonstrated sample IDs.")
            oracle_target = np.stack([oracle_by_id[str(row["sample_id"])] for row in demo_rows]) @ transition_basis
            oracle_target = _expected_by_base(oracle_target, demo_rows)
            result_oracle = _run_incremental_split(
                c_demo,
                f_demo,
                oracle_target,
                demo_rows,
                bootstrap_iterations=bootstrap_iterations,
                seed=seed + 17,
            )
            result["oracle_target_cell_id"] = oracle_record["cell_id"]
            result["oracle_coordinate_metrics"] = result_oracle
            result["oracle_incremental_prior_gate"] = incremental_prior_gate(result_oracle)
            for key, value in result_oracle.items():
                if key.startswith("delta_r2"):
                    atlas_by_id[str(f_record["cell_id"])][key] = value
            validation_f, validation_rows = _subset(
                f_demo,
                demo_rows,
                lambda row: str(row["split"]) == "validation",
            )
            variance_records[str(f_record["cell_id"])] = analyze_substrate_variance(
                values=validation_f,
                rows=validation_rows,
                transition_basis=transition_basis,
                background_basis=background_basis,
            )
        result["incremental_prior_gate"] = incremental_prior_gate(result)
        incremental_records.append(result)

    candidates = select_candidate_cells(atlas_rows, max_candidates=12)
    store.write_parquet("feature_atlas.parquet", atlas_rows)
    store.append_jsonl("incremental_probe_results.jsonl", incremental_records)
    store.write_json("variance_decomposition.json", variance_records)
    store.write_json("candidate_cells.json", candidates)
    _write_available_heatmaps(store, atlas_rows)
    category = _stage_a_category(atlas_rows, incremental_records)
    store.write_markdown(
        "report.md",
        claim_bounded_report(
            run_id=run_id,
            semantics_status="passed",
            study_category=category,
            evidence=[
                "Stage A metrics use train-fitted bases and validation-only selection.",
                f"Candidate list frozen at {len(candidates)} K/V cells before test intervention.",
            ],
            limitations=[
                "Test split and Action Expert cache interventions have not been evaluated by Stage A.",
                "A positive residualized TNR is labelled linearly extractable, not natively disentangled.",
            ],
        ),
    )
    return store.root


def _run_incremental_split(
    c_values: np.ndarray,
    f_values: np.ndarray,
    target: np.ndarray,
    rows: Sequence[Mapping[str, Any]],
    *,
    bootstrap_iterations: int,
    seed: int,
) -> dict[str, Any]:
    train_mask = np.asarray([str(row["split"]) == "train" and int(row["seed"]) != 3 for row in rows])
    eval_mask = np.asarray([str(row["split"]) == "validation" and int(row["seed"]) == 3 for row in rows])
    if train_mask.sum() < 2 or eval_mask.sum() < 2:
        raise ValueError("Incremental probe requires train seeds 0-2 and validation held-out seed 3.")
    result = analyze_incremental_probe(
        c_train=c_values[train_mask],
        f_train=f_values[train_mask],
        target_train=target[train_mask],
        train_rows=[dict(row) for row, keep in zip(rows, train_mask) if keep],
        c_eval=c_values[eval_mask],
        f_eval=f_values[eval_mask],
        target_eval=target[eval_mask],
        eval_rows=[dict(row) for row, keep in zip(rows, eval_mask) if keep],
        bootstrap_iterations=bootstrap_iterations,
        seed=seed,
    )
    result["stability"] = _incremental_stability(
        c_values,
        f_values,
        target,
        rows,
        bootstrap_iterations=max(100, bootstrap_iterations // 5),
        seed=seed,
    )
    return result


def _incremental_stability(
    c_values: np.ndarray,
    f_values: np.ndarray,
    target: np.ndarray,
    rows: Sequence[Mapping[str, Any]],
    *,
    bootstrap_iterations: int,
    seed: int,
) -> dict[str, Any]:
    folds: dict[str, Any] = {}
    specifications = []
    for task in sorted({row["task_id"] for row in rows}, key=str):
        specifications.append((f"task_{task}", lambda row, task=task: row["task_id"] != task, lambda row, task=task: row["task_id"] == task))
    for background in sorted({row["background_id"] for row in rows}, key=str):
        specifications.append((f"background_{background}", lambda row, background=background: row["background_id"] != background, lambda row, background=background: row["background_id"] == background))
    specifications.append(("seed_3", lambda row: int(row["seed"]) != 3, lambda row: int(row["seed"]) == 3))
    for index, (name, train_group, eval_group) in enumerate(specifications):
        train_mask = np.asarray([str(row["split"]) == "train" and train_group(row) for row in rows])
        eval_mask = np.asarray([str(row["split"]) == "validation" and eval_group(row) for row in rows])
        if train_mask.sum() < 2 or eval_mask.sum() < 2:
            folds[name] = {"status": "insufficient_rows"}
            continue
        metrics = analyze_incremental_probe(
            c_train=c_values[train_mask],
            f_train=f_values[train_mask],
            target_train=target[train_mask],
            train_rows=[dict(row) for row, keep in zip(rows, train_mask) if keep],
            c_eval=c_values[eval_mask],
            f_eval=f_values[eval_mask],
            target_eval=target[eval_mask],
            eval_rows=[dict(row) for row, keep in zip(rows, eval_mask) if keep],
            bootstrap_iterations=bootstrap_iterations,
            seed=seed + index + 1,
        )
        folds[name] = {
            "delta_r2_Fsub_given_C": metrics["delta_r2_Fsub_given_C"],
            "delta_r2_ci95": metrics["delta_r2_ci95"],
        }
    return folds


def _select_alignment_oracle(
    deployed: Mapping[str, Any],
    oracle_records: Sequence[Mapping[str, Any]],
) -> Mapping[str, Any] | None:
    explicit = deployed.get("alignment_oracle_cell_id")
    if explicit is not None:
        matches = [record for record in oracle_records if record["cell_id"] == explicit]
        if not matches:
            raise ValueError(f"Unknown alignment_oracle_cell_id {explicit!r}.")
        return matches[0]
    matches = [
        record
        for record in oracle_records
        if int(record["layer"]) == int(deployed["layer"])
        and str(record["feature_type"]).lower() == str(deployed["feature_type"]).lower()
    ]
    return min(matches, key=lambda record: float(record["sigma"])) if matches else None


def _assert_same_samples(
    left_rows: Sequence[Mapping[str, Any]],
    right_rows: Sequence[Mapping[str, Any]],
    left_name: Any,
    right_name: Any,
) -> None:
    left = [str(row["sample_id"]) for row in left_rows]
    right = [str(row["sample_id"]) for row in right_rows]
    if left != right:
        raise ValueError(f"Feature cells {left_name!r} and {right_name!r} do not share ordered sample IDs.")


def _as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, np.integer)):
        return bool(value)
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"true", "1", "yes"}:
            return True
        if normalized in {"false", "0", "no"}:
            return False
    raise ValueError(f"is_demonstrated must be boolean-like, got {value!r}.")


def _write_available_heatmaps(store: ArtifactStore, rows: Sequence[Mapping[str, Any]]) -> None:
    for metric in ("k95", "raw_tnr", "residualized_tnr", "delta_r2_Fsub_given_C"):
        metric_rows = [row for row in rows if metric in row]
        if metric_rows:
            store.write_heatmap_svg(f"heatmaps/{metric}.svg", metric_rows, metric=metric)


def _stage_a_category(
    atlas_rows: Sequence[Mapping[str, Any]],
    incremental_records: Sequence[Mapping[str, Any]],
) -> str:
    raw = [float(row["raw_tnr"]) for row in atlas_rows if "raw_tnr" in row and np.isfinite(row["raw_tnr"])]
    residual = [
        float(row["residualized_tnr"])
        for row in atlas_rows
        if "residualized_tnr" in row and np.isfinite(row["residualized_tnr"])
    ]
    if not raw:
        return "No reproducible transition geometry"
    if max(raw) <= 1.0 and residual and max(residual) > 1.0:
        return "Mixed but linearly extractable"
    return "Oracle transition geometry only"
