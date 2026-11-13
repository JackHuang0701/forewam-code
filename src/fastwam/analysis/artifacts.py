"""Reproducibility manifest and bounded artifact writers for the WAN atlas."""

from __future__ import annotations

import hashlib
import inspect
import json
import subprocess
from collections.abc import Iterable, Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional


DEFAULT_OUTPUT_ROOT = Path("analysis/wan21_future_substrate")
VERSION_LABEL = "wan21_frozen_feature_diagnosis_v3"


def validate_wan21_checkpoint_contract(
    config: Mapping[str, Any],
    *,
    allow_crfd_registers: bool = False,
) -> dict[str, Any]:
    """Validate supported WAN2.1 Future-KV settings before model loading."""
    missing: list[str] = []
    expected: dict[str, Any] = {
        "action_reads_future_video_kv": True,
        "future_video_kv_sigma": 1.0,
        "stopgrad_video_kv_for_action": False,
    }
    if allow_crfd_registers:
        expected.update(
            {
                "registers.enabled": True,
                "registers.num_readability_tokens": 0,
                "registers.slot_order": "CRFD",
            }
        )
    else:
        expected["registers.enabled"] = False

    def lookup(path: str) -> Any:
        roots = [config]
        if isinstance(config.get("model"), Mapping):
            roots.append(config["model"])
        path_parts = path.split(".")
        for root in roots:
            value: Any = root
            parts = path_parts if root is config else [part for part in path_parts if part != "model"]
            for part in parts:
                if not isinstance(value, Mapping) or part not in value:
                    value = None
                    break
                value = value[part]
            if value is not None:
                return value
        return None

    mismatches = {}
    for path, wanted in expected.items():
        actual = lookup(path)
        if actual is None:
            missing.append(path)
        elif path == "future_video_kv_sigma":
            if abs(float(actual) - float(wanted)) > 1e-8:
                mismatches[path] = {"actual": actual, "expected": wanted}
        elif actual != wanted:
            mismatches[path] = {"actual": actual, "expected": wanted}
    if allow_crfd_registers:
        dynamics_tokens = lookup("registers.num_dynamics_tokens")
        if dynamics_tokens is None:
            missing.append("registers.num_dynamics_tokens")
        elif int(dynamics_tokens) <= 0:
            mismatches["registers.num_dynamics_tokens"] = {
                "actual": dynamics_tokens,
                "expected": "> 0",
            }
    if missing or mismatches:
        raise ValueError(f"WAN2.1 checkpoint contract failed: missing={missing}, mismatches={mismatches}")
    return {"status": "passed", "expected": expected}


def sha256_file(path: Path, *, chunk_size: int = 8 * 1024 * 1024) -> str:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def imported_source_contract(objects: Mapping[str, Any]) -> dict[str, dict[str, str]]:
    contract: dict[str, dict[str, str]] = {}
    for name, value in objects.items():
        source_path = inspect.getsourcefile(value) or inspect.getfile(value)
        contract[str(name)] = {
            "source_path": str(Path(source_path).resolve()),
            "signature": str(inspect.signature(value)),
        }
    return contract


def git_worktree_state(repo_root: Path) -> dict[str, Any]:
    repo_root = Path(repo_root).resolve()

    probe = subprocess.run(
        ["git", "rev-parse", "--is-inside-work-tree"],
        cwd=repo_root,
        check=False,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    if probe.returncode != 0 or probe.stdout.strip() != "true":
        return {
            "repo_root": str(repo_root),
            "available": False,
            "reason": "not-a-git-worktree",
        }

    def run(*args: str) -> str:
        result = subprocess.run(
            ["git", *args],
            cwd=repo_root,
            check=True,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        return result.stdout.strip()

    status = run("status", "--porcelain=v1", "--untracked-files=all")
    return {
        "repo_root": str(repo_root),
        "head": run("rev-parse", "HEAD"),
        "branch": run("rev-parse", "--abbrev-ref", "HEAD"),
        "dirty": bool(status),
        "status_porcelain": status.splitlines(),
        "status_sha256": hashlib.sha256(status.encode("utf-8")).hexdigest(),
    }


def model_parameter_versions(model: Any) -> dict[str, dict[str, Any]]:
    """Capture tensor version counters so analysis-time in-place updates fail verification."""
    result: dict[str, dict[str, Any]] = {}
    for name, parameter in model.named_parameters():
        result[name] = {
            "shape": list(parameter.shape),
            "dtype": str(parameter.dtype),
            "device": str(parameter.device),
            "requires_grad": bool(parameter.requires_grad),
            "version": int(parameter._version),
            "data_ptr": int(parameter.data_ptr()),
        }
    return result


def assert_analysis_contract_unchanged(
    *,
    before_parameters: Mapping[str, Any],
    after_parameters: Mapping[str, Any],
    before_sources: Mapping[str, Any],
    after_sources: Mapping[str, Any],
    checkpoint_path: Path,
    checkpoint_sha256: str,
) -> None:
    if dict(before_parameters) != dict(after_parameters):
        raise RuntimeError("Model parameter identity/version contract changed during frozen-feature analysis.")
    if dict(before_sources) != dict(after_sources):
        raise RuntimeError("Imported source path or function signature changed during analysis.")
    if sha256_file(checkpoint_path) != str(checkpoint_sha256):
        raise RuntimeError("Checkpoint SHA-256 changed during analysis.")


class FrozenAnalysisGuard:
    """Context manager for collection code that must not mutate model/checkpoint/source state."""

    def __init__(
        self,
        *,
        model: Any,
        source_objects: Mapping[str, Any],
        checkpoint_path: Path,
    ) -> None:
        self.model = model
        self.source_objects = dict(source_objects)
        self.checkpoint_path = Path(checkpoint_path)
        self.checkpoint_sha256 = sha256_file(self.checkpoint_path)
        self.before_parameters: dict[str, Any] | None = None
        self.before_sources: dict[str, Any] | None = None

    def __enter__(self) -> "FrozenAnalysisGuard":
        self.before_parameters = model_parameter_versions(self.model)
        self.before_sources = imported_source_contract(self.source_objects)
        return self

    def __exit__(self, exc_type: Any, exc_value: Any, traceback: Any) -> bool:
        if exc_type is not None:
            return False
        assert self.before_parameters is not None and self.before_sources is not None
        assert_analysis_contract_unchanged(
            before_parameters=self.before_parameters,
            after_parameters=model_parameter_versions(self.model),
            before_sources=self.before_sources,
            after_sources=imported_source_contract(self.source_objects),
            checkpoint_path=self.checkpoint_path,
            checkpoint_sha256=self.checkpoint_sha256,
        )
        return False


def build_manifest(
    *,
    run_id: str,
    repo_root: Path,
    checkpoint_path: Path,
    hydra_config_path: Path,
    dataset_stats_path: Path,
    source_contract: Mapping[str, Any],
    model_metadata: Mapping[str, Any],
    storage_preflight: Mapping[str, Any],
    cli_arguments: Optional[Mapping[str, Any]] = None,
) -> dict[str, Any]:
    checkpoint_path = Path(checkpoint_path).resolve()
    hydra_config_path = Path(hydra_config_path).resolve()
    dataset_stats_path = Path(dataset_stats_path).resolve()
    return {
        "run_id": str(run_id),
        "version_label": VERSION_LABEL,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "verification_status": "UNVERIFIED",
        "scope": "frozen WAN2.1 feature diagnosis; no training, WA-LQR, Jacobian, or Riccati",
        "checkpoint": {"path": str(checkpoint_path), "sha256": sha256_file(checkpoint_path)},
        "hydra_config": {"path": str(hydra_config_path), "sha256": sha256_file(hydra_config_path)},
        "dataset_stats": {"path": str(dataset_stats_path), "sha256": sha256_file(dataset_stats_path)},
        "source_contract": dict(source_contract),
        "model_metadata": dict(model_metadata),
        "worktree": git_worktree_state(repo_root),
        "storage_preflight": dict(storage_preflight),
        "cli_arguments": {} if cli_arguments is None else dict(cli_arguments),
        "claim_boundary": [
            "Fgt-oracle is not deployment evidence.",
            "Residualized geometry means linearly extractable, not natively disentangled.",
            "PAR_seed alone is substrate nuisance geometry, not transition-prior evidence.",
            "No result from this study establishes OOD robustness improvement or a deployable D-KV.",
        ],
    }


class ArtifactStore:
    def __init__(self, run_id: str, *, output_root: Path = DEFAULT_OUTPUT_ROOT) -> None:
        self.run_id = str(run_id)
        if not self.run_id or self.run_id in {".", ".."} or "/" in self.run_id:
            raise ValueError(f"Invalid run_id {run_id!r}.")
        self.root = Path(output_root).resolve() / self.run_id
        self.root.mkdir(parents=True, exist_ok=False)

    def path(self, relative: str) -> Path:
        target = (self.root / relative).resolve()
        if self.root not in target.parents:
            raise ValueError(f"Artifact path escapes run directory: {relative!r}.")
        target.parent.mkdir(parents=True, exist_ok=True)
        return target

    def write_json(self, relative: str, payload: Any) -> Path:
        target = self.path(relative)
        target.write_text(json.dumps(payload, indent=2, sort_keys=True, default=_json_default) + "\n", encoding="utf-8")
        return target

    def append_jsonl(self, relative: str, records: Iterable[Mapping[str, Any]]) -> Path:
        target = self.path(relative)
        with target.open("a", encoding="utf-8") as handle:
            for record in records:
                handle.write(json.dumps(dict(record), sort_keys=True, default=_json_default) + "\n")
        return target

    def write_parquet(self, relative: str, records: Sequence[Mapping[str, Any]]) -> Path:
        try:
            import pandas as pd
        except ImportError as error:
            raise RuntimeError("Writing required Parquet artifacts needs the project pandas/pyarrow dependencies.") from error
        target = self.path(relative)
        pd.DataFrame([dict(record) for record in records]).to_parquet(target, index=False)
        return target

    def write_markdown(self, relative: str, text: str) -> Path:
        target = self.path(relative)
        target.write_text(text.rstrip() + "\n", encoding="utf-8")
        return target

    def write_heatmap_svg(
        self,
        relative: str,
        records: Sequence[Mapping[str, Any]],
        *,
        metric: str,
    ) -> Path:
        """Write a dependency-free layer-by-sigma heatmap for one atlas metric."""
        cells = [
            (int(row["layer"]), float(row["sigma"]), float(row[metric]))
            for row in records
            if metric in row and row[metric] is not None
        ]
        if not cells:
            raise ValueError(f"No finite cells available for heatmap metric {metric!r}.")
        layers = sorted({cell[0] for cell in cells})
        sigmas = sorted({cell[1] for cell in cells})
        lookup = {(layer, sigma): value for layer, sigma, value in cells}
        finite = [value for value in lookup.values() if value == value and abs(value) != float("inf")]
        if not finite:
            raise ValueError(f"No finite values available for heatmap metric {metric!r}.")
        low, high = min(finite), max(finite)
        cell_w, cell_h, margin_x, margin_y = 32, 28, 90, 55
        width = margin_x + cell_w * len(layers) + 20
        height = margin_y + cell_h * len(sigmas) + 45
        elements = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
            '<rect width="100%" height="100%" fill="#fffdf7"/>',
            f'<text x="{margin_x}" y="22" font-family="monospace" font-size="14" fill="#17231d">{metric}</text>',
        ]
        for column, layer in enumerate(layers):
            x = margin_x + column * cell_w
            elements.append(
                f'<text x="{x + cell_w / 2}" y="{margin_y - 8}" text-anchor="middle" '
                f'font-family="monospace" font-size="10">{layer}</text>'
            )
        for row_index, sigma in enumerate(sigmas):
            y = margin_y + row_index * cell_h
            elements.append(
                f'<text x="{margin_x - 8}" y="{y + 18}" text-anchor="end" '
                f'font-family="monospace" font-size="10">{sigma:g}</text>'
            )
            for column, layer in enumerate(layers):
                value = lookup.get((layer, sigma), float("nan"))
                fill = "#e7e2d8" if value != value else _heat_color(value, low, high)
                x = margin_x + column * cell_w
                elements.append(
                    f'<rect x="{x}" y="{y}" width="{cell_w - 1}" height="{cell_h - 1}" fill="{fill}"/>'
                )
        elements.extend(
            [
                f'<text x="{margin_x + cell_w * len(layers) / 2}" y="{height - 8}" text-anchor="middle" '
                'font-family="monospace" font-size="11">WAN layer</text>',
                f'<text x="18" y="{margin_y + cell_h * len(sigmas) / 2}" text-anchor="middle" '
                'font-family="monospace" font-size="11" transform="rotate(-90 18 '
                f'{margin_y + cell_h * len(sigmas) / 2})">sigma</text>',
                "</svg>",
            ]
        )
        target = self.path(relative)
        target.write_text("\n".join(elements) + "\n", encoding="utf-8")
        return target


def claim_bounded_report(
    *,
    run_id: str,
    semantics_status: str,
    study_category: str,
    evidence: Sequence[str],
    limitations: Sequence[str],
) -> str:
    allowed = {
        "No reproducible transition geometry",
        "Oracle transition geometry only",
        "Mixed but linearly extractable",
        "Deployed incremental action-relevant transition prior",
    }
    if study_category not in allowed:
        raise ValueError(f"Unsupported study conclusion {study_category!r}.")
    evidence_lines = "\n".join(f"- {item}" for item in evidence) or "- No load-bearing evidence recorded."
    limitation_lines = "\n".join(f"- {item}" for item in limitations)
    return f"""# WAN2.1 Future-Substrate Feature Diagnosis

- Run: `{run_id}`
- Semantics gate: `{semantics_status}`
- Study-level category: **{study_category}**

## Evidence

{evidence_lines}

## Claim Boundary

This frozen-feature study does not claim native action/background disentanglement, a deployable `D-KV`, WA-LQR efficacy, or OOD robustness improvement. `Fgt-oracle` results diagnose representation capacity only. Background-residualized results establish linear extractability only unless the corresponding raw feature is also background-stable.

## Limitations

{limitation_lines}
"""


def _json_default(value: Any) -> Any:
    if hasattr(value, "tolist"):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable.")


def _heat_color(value: float, low: float, high: float) -> str:
    fraction = 0.5 if high <= low else min(1.0, max(0.0, (value - low) / (high - low)))
    start = (242, 211, 129)
    end = (19, 100, 91)
    rgb = tuple(round(left + fraction * (right - left)) for left, right in zip(start, end))
    return "#" + "".join(f"{channel:02x}" for channel in rgb)
