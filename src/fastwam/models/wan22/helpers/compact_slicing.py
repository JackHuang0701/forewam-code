from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch


DEFAULT_TEACHER_MODEL_CONFIG = {
    "hidden_dim": 3072,
    "ffn_dim": 14336,
    "num_heads": 24,
    "num_layers": 30,
    "attn_head_dim": 128,
}


def _as_int_list(values: Sequence[int] | torch.Tensor | None, name: str) -> list[int] | None:
    if values is None:
        return None
    if isinstance(values, torch.Tensor):
        values = values.detach().cpu().tolist()
    try:
        out = [int(v) for v in values]
    except TypeError as exc:
        raise ValueError(f"`{name}` must be a sequence of ints, got {type(values)}") from exc
    if len(set(out)) != len(out):
        raise ValueError(f"`{name}` contains duplicate indices.")
    return out


def _get_int(config: Mapping[str, Any], *names: str) -> int:
    for name in names:
        if name in config and config[name] is not None:
            return int(config[name])
    raise KeyError(f"Missing one of config keys: {names}")


def select_evenly_spaced_indices(total: int, keep: int) -> list[int]:
    if keep > total:
        raise ValueError(f"Cannot keep {keep} indices from total {total}")
    if keep == total:
        return list(range(total))
    steps = torch.linspace(0, total - 1, steps=keep)
    indices = torch.round(steps).to(torch.long).tolist()
    deduped: list[int] = []
    seen = set()
    for idx in indices:
        if idx not in seen:
            deduped.append(int(idx))
            seen.add(int(idx))
    cursor = 0
    while len(deduped) < keep:
        if cursor not in seen:
            deduped.append(cursor)
            seen.add(cursor)
        cursor += 1
    return sorted(deduped)


def select_head_group_indices(total_heads: int, keep_heads: int, head_dim: int) -> list[int]:
    head_indices = select_evenly_spaced_indices(total_heads, keep_heads)
    hidden_indices: list[int] = []
    for head_idx in head_indices:
        start = int(head_idx) * int(head_dim)
        hidden_indices.extend(range(start, start + int(head_dim)))
    return hidden_indices


def select_ffn_indices(total_ffn_dim: int, keep_ffn_dim: int) -> list[int]:
    return select_evenly_spaced_indices(total_ffn_dim, keep_ffn_dim)


def hidden_indices_from_heads(head_indices: Sequence[int], head_dim: int) -> list[int]:
    hidden_indices: list[int] = []
    for head_idx in head_indices:
        start = int(head_idx) * int(head_dim)
        hidden_indices.extend(range(start, start + int(head_dim)))
    return hidden_indices


def _slice_vector(vector: torch.Tensor, indices: Sequence[int]) -> torch.Tensor:
    idx = torch.as_tensor(indices, dtype=torch.long, device=vector.device)
    return vector.index_select(0, idx).clone()


def _slice_linear(
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    row_indices: Sequence[int] | None = None,
    col_indices: Sequence[int] | None = None,
) -> dict[str, torch.Tensor]:
    out = weight
    if row_indices is not None:
        rows = torch.as_tensor(row_indices, dtype=torch.long, device=out.device)
        out = out.index_select(0, rows)
    if col_indices is not None:
        cols = torch.as_tensor(col_indices, dtype=torch.long, device=out.device)
        out = out.index_select(1, cols)
    result = {"weight": out.clone()}
    if bias is not None:
        if row_indices is None:
            result["bias"] = bias.clone()
        else:
            result["bias"] = _slice_vector(bias, row_indices)
    return result


def _slice_conv3d_out_channels(
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    out_indices: Sequence[int],
) -> dict[str, torch.Tensor]:
    rows = torch.as_tensor(out_indices, dtype=torch.long, device=weight.device)
    result = {"weight": weight.index_select(0, rows).clone()}
    if bias is not None:
        result["bias"] = _slice_vector(bias, out_indices)
    return result


def _build_time_projection_row_indices(hidden_indices: Sequence[int], teacher_dim: int, groups: int = 6) -> list[int]:
    rows: list[int] = []
    for group_idx in range(groups):
        offset = group_idx * int(teacher_dim)
        rows.extend(offset + int(idx) for idx in hidden_indices)
    return rows


def _copy_non_block_state(
    teacher_state: Mapping[str, torch.Tensor],
    student_state: dict[str, torch.Tensor],
    hidden_indices: Sequence[int],
    teacher_dim: int,
) -> None:
    patch = _slice_conv3d_out_channels(
        teacher_state["patch_embedding.weight"],
        teacher_state.get("patch_embedding.bias"),
        hidden_indices,
    )
    student_state["patch_embedding.weight"] = patch["weight"]
    if "bias" in patch:
        student_state["patch_embedding.bias"] = patch["bias"]

    text0 = _slice_linear(
        teacher_state["text_embedding.0.weight"],
        teacher_state.get("text_embedding.0.bias"),
        row_indices=hidden_indices,
    )
    student_state["text_embedding.0.weight"] = text0["weight"]
    if "bias" in text0:
        student_state["text_embedding.0.bias"] = text0["bias"]

    text2 = _slice_linear(
        teacher_state["text_embedding.2.weight"],
        teacher_state.get("text_embedding.2.bias"),
        row_indices=hidden_indices,
        col_indices=hidden_indices,
    )
    student_state["text_embedding.2.weight"] = text2["weight"]
    if "bias" in text2:
        student_state["text_embedding.2.bias"] = text2["bias"]

    time0 = _slice_linear(
        teacher_state["time_embedding.0.weight"],
        teacher_state.get("time_embedding.0.bias"),
        row_indices=hidden_indices,
    )
    student_state["time_embedding.0.weight"] = time0["weight"]
    if "bias" in time0:
        student_state["time_embedding.0.bias"] = time0["bias"]

    time2 = _slice_linear(
        teacher_state["time_embedding.2.weight"],
        teacher_state.get("time_embedding.2.bias"),
        row_indices=hidden_indices,
        col_indices=hidden_indices,
    )
    student_state["time_embedding.2.weight"] = time2["weight"]
    if "bias" in time2:
        student_state["time_embedding.2.bias"] = time2["bias"]

    time_rows = _build_time_projection_row_indices(hidden_indices, teacher_dim, groups=6)
    time_proj = _slice_linear(
        teacher_state["time_projection.1.weight"],
        teacher_state.get("time_projection.1.bias"),
        row_indices=time_rows,
        col_indices=hidden_indices,
    )
    student_state["time_projection.1.weight"] = time_proj["weight"]
    if "bias" in time_proj:
        student_state["time_projection.1.bias"] = time_proj["bias"]

    head = _slice_linear(
        teacher_state["head.head.weight"],
        teacher_state.get("head.head.bias"),
        col_indices=hidden_indices,
    )
    student_state["head.head.weight"] = head["weight"]
    if "bias" in head:
        student_state["head.head.bias"] = head["bias"]
    student_state["head.modulation"] = teacher_state["head.modulation"][:, :, hidden_indices].clone()


def _copy_block_state(
    teacher_state: Mapping[str, torch.Tensor],
    student_state: dict[str, torch.Tensor],
    teacher_idx: int,
    student_idx: int,
    hidden_indices: Sequence[int],
    ffn_indices: Sequence[int],
) -> None:
    teacher_prefix = f"blocks.{teacher_idx}."
    student_prefix = f"blocks.{student_idx}."

    def t(name: str) -> str:
        return teacher_prefix + name

    def s(name: str) -> str:
        return student_prefix + name

    for norm_name in [
        "self_attn.norm_q.weight",
        "self_attn.norm_k.weight",
        "cross_attn.norm_q.weight",
        "cross_attn.norm_k.weight",
        "norm3.weight",
        "norm3.bias",
    ]:
        if t(norm_name) in teacher_state:
            student_state[s(norm_name)] = _slice_vector(teacher_state[t(norm_name)], hidden_indices)

    for attn_name in [
        "self_attn.q",
        "self_attn.k",
        "self_attn.v",
        "self_attn.o",
        "cross_attn.q",
        "cross_attn.k",
        "cross_attn.v",
        "cross_attn.o",
    ]:
        sliced = _slice_linear(
            teacher_state[t(f"{attn_name}.weight")],
            teacher_state.get(t(f"{attn_name}.bias")),
            row_indices=hidden_indices,
            col_indices=hidden_indices,
        )
        student_state[s(f"{attn_name}.weight")] = sliced["weight"]
        if "bias" in sliced:
            student_state[s(f"{attn_name}.bias")] = sliced["bias"]

    ffn0 = _slice_linear(
        teacher_state[t("ffn.0.weight")],
        teacher_state.get(t("ffn.0.bias")),
        row_indices=ffn_indices,
        col_indices=hidden_indices,
    )
    student_state[s("ffn.0.weight")] = ffn0["weight"]
    if "bias" in ffn0:
        student_state[s("ffn.0.bias")] = ffn0["bias"]

    ffn2 = _slice_linear(
        teacher_state[t("ffn.2.weight")],
        teacher_state.get(t("ffn.2.bias")),
        row_indices=hidden_indices,
        col_indices=ffn_indices,
    )
    student_state[s("ffn.2.weight")] = ffn2["weight"]
    if "bias" in ffn2:
        student_state[s("ffn.2.bias")] = ffn2["bias"]

    student_state[s("modulation")] = teacher_state[t("modulation")][:, :, hidden_indices].clone()


def load_compact_slicing_metadata(path: str | Path) -> dict[str, Any]:
    p = Path(path)
    with p.open("r", encoding="utf-8") as f:
        if p.suffix.lower() == ".json":
            data = json.load(f)
        else:
            try:
                import yaml
            except ImportError as exc:
                raise ImportError("PyYAML is required to load non-JSON compact slicing metadata.") from exc
            data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"Compact slicing metadata must be a mapping, got {type(data)} from {p}")
    if "compact_slicing" in data and isinstance(data["compact_slicing"], dict):
        return dict(data["compact_slicing"])
    return dict(data)


def normalize_compact_slicing_config(
    compact_slicing: Mapping[str, Any] | None,
    student_model_config: Mapping[str, Any],
    base_dir: str | Path | None = None,
) -> dict[str, Any] | None:
    if not compact_slicing or not bool(compact_slicing.get("enabled", False)):
        return None

    spec = dict(compact_slicing)
    metadata_path = spec.get("metadata_path")
    if metadata_path:
        p = Path(str(metadata_path))
        if not p.is_absolute() and base_dir is not None:
            p = Path(base_dir) / p
        if not p.is_file():
            raise FileNotFoundError(f"compact_slicing.metadata_path does not exist: {p}")
        metadata = load_compact_slicing_metadata(p)
        metadata.update({k: v for k, v in spec.items() if v is not None})
        spec = metadata

    teacher_model_config = dict(DEFAULT_TEACHER_MODEL_CONFIG)
    if isinstance(spec.get("teacher_model_config"), Mapping):
        teacher_model_config.update(spec["teacher_model_config"])
    for src, dst in [
        ("teacher_hidden_dim", "hidden_dim"),
        ("teacher_ffn_dim", "ffn_dim"),
        ("teacher_num_heads", "num_heads"),
        ("teacher_num_layers", "num_layers"),
        ("teacher_attn_head_dim", "attn_head_dim"),
    ]:
        if src in spec and spec[src] is not None:
            teacher_model_config[dst] = int(spec[src])

    student_layers = _get_int(student_model_config, "num_layers")
    student_hidden_dim = _get_int(student_model_config, "hidden_dim", "dim")
    student_heads = _get_int(student_model_config, "num_heads")
    student_head_dim = _get_int(student_model_config, "attn_head_dim", "head_dim")
    student_ffn_dim = _get_int(student_model_config, "ffn_dim")

    teacher_layer_mapping = _as_int_list(spec.get("teacher_layer_mapping"), "teacher_layer_mapping")
    if teacher_layer_mapping is None:
        raise ValueError("compact_slicing.teacher_layer_mapping is required.")
    if len(teacher_layer_mapping) != student_layers:
        raise ValueError(
            f"teacher_layer_mapping length {len(teacher_layer_mapping)} must match student num_layers {student_layers}."
        )
    teacher_layers = int(teacher_model_config["num_layers"])
    if any(layer < 1 or layer > teacher_layers for layer in teacher_layer_mapping):
        raise ValueError(f"teacher_layer_mapping values must be in [1, {teacher_layers}].")
    if any(a >= b for a, b in zip(teacher_layer_mapping, teacher_layer_mapping[1:])):
        raise ValueError("teacher_layer_mapping must be strictly increasing.")

    teacher_heads = int(teacher_model_config["num_heads"])
    teacher_head_dim = int(teacher_model_config.get("attn_head_dim") or int(teacher_model_config["hidden_dim"]) // teacher_heads)
    head_indices = _as_int_list(spec.get("head_indices"), "head_indices")
    if head_indices is None:
        head_indices = select_evenly_spaced_indices(teacher_heads, student_heads)
    if len(head_indices) != student_heads:
        raise ValueError(f"head_indices length {len(head_indices)} must match student num_heads {student_heads}.")
    if any(idx < 0 or idx >= teacher_heads for idx in head_indices):
        raise ValueError(f"head_indices values must be in [0, {teacher_heads - 1}].")

    hidden_indices = _as_int_list(spec.get("hidden_indices"), "hidden_indices")
    if hidden_indices is None:
        hidden_indices = hidden_indices_from_heads(head_indices, teacher_head_dim)
    if len(hidden_indices) != student_hidden_dim:
        raise ValueError(
            f"hidden_indices length {len(hidden_indices)} must match student hidden_dim {student_hidden_dim}."
        )
    if student_hidden_dim != student_heads * student_head_dim:
        raise ValueError(
            "Compact WanVideoDiT currently expects hidden_dim == num_heads * attn_head_dim; "
            f"got {student_hidden_dim} vs {student_heads} * {student_head_dim}."
        )

    ffn_indices = _as_int_list(spec.get("ffn_indices"), "ffn_indices")
    teacher_ffn_dim = int(teacher_model_config["ffn_dim"])
    if ffn_indices is None:
        ffn_indices = select_ffn_indices(teacher_ffn_dim, student_ffn_dim)
    if len(ffn_indices) != student_ffn_dim:
        raise ValueError(f"ffn_indices length {len(ffn_indices)} must match student ffn_dim {student_ffn_dim}.")
    if any(idx < 0 or idx >= teacher_ffn_dim for idx in ffn_indices):
        raise ValueError(f"ffn_indices values must be in [0, {teacher_ffn_dim - 1}].")

    return {
        "enabled": True,
        "teacher_model_config": teacher_model_config,
        "student_model_config": dict(student_model_config),
        "teacher_layer_mapping": teacher_layer_mapping,
        "head_indices": head_indices,
        "hidden_indices": hidden_indices,
        "ffn_indices": ffn_indices,
        "source": spec.get("source", "compact_slicing"),
    }


def build_structured_sliced_wan_state_dict(
    teacher_state: Mapping[str, torch.Tensor],
    teacher_model_config: Mapping[str, Any],
    student_model_config: Mapping[str, Any],
    teacher_layer_mapping: Sequence[int],
    hidden_indices: Sequence[int] | None = None,
    ffn_indices: Sequence[int] | None = None,
) -> dict[str, torch.Tensor]:
    teacher_dim = _get_int(teacher_model_config, "hidden_dim", "dim")
    teacher_heads = _get_int(teacher_model_config, "num_heads")
    teacher_head_dim = _get_int(teacher_model_config, "attn_head_dim", "head_dim")
    teacher_ffn_dim = _get_int(teacher_model_config, "ffn_dim")

    student_dim = _get_int(student_model_config, "hidden_dim", "dim")
    student_heads = _get_int(student_model_config, "num_heads")
    student_ffn_dim = _get_int(student_model_config, "ffn_dim")
    student_layers = _get_int(student_model_config, "num_layers")

    if len(teacher_layer_mapping) != student_layers:
        raise ValueError(
            f"Layer mapping length {len(teacher_layer_mapping)} must match student num_layers {student_layers}."
        )

    if hidden_indices is None:
        hidden_indices = select_head_group_indices(teacher_heads, student_heads, teacher_head_dim)
    else:
        hidden_indices = list(map(int, hidden_indices))
    if len(hidden_indices) != student_dim:
        raise ValueError(f"hidden_indices length {len(hidden_indices)} must match student hidden_dim {student_dim}.")

    if ffn_indices is None:
        ffn_indices = select_ffn_indices(teacher_ffn_dim, student_ffn_dim)
    else:
        ffn_indices = list(map(int, ffn_indices))
    if len(ffn_indices) != student_ffn_dim:
        raise ValueError(f"ffn_indices length {len(ffn_indices)} must match student ffn_dim {student_ffn_dim}.")

    student_state: dict[str, torch.Tensor] = {}
    _copy_non_block_state(
        teacher_state=teacher_state,
        student_state=student_state,
        hidden_indices=hidden_indices,
        teacher_dim=teacher_dim,
    )

    for student_idx, teacher_layer in enumerate(teacher_layer_mapping):
        _copy_block_state(
            teacher_state=teacher_state,
            student_state=student_state,
            teacher_idx=int(teacher_layer) - 1,
            student_idx=student_idx,
            hidden_indices=hidden_indices,
            ffn_indices=ffn_indices,
        )

    return student_state
