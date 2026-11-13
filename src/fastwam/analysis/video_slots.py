from __future__ import annotations

from typing import Mapping, Optional, Union


SLOT_GROUPS = ("C", "R", "D", "F")
SLOT_ORDERS = ("CRDF", "CRFD")
VideoLayout = dict[str, Union[int, str]]


def _slot_order(layout: Mapping[str, object]) -> str:
    order = layout.get("slot_order", "CRDF")
    if not isinstance(order, str) or order not in SLOT_ORDERS:
        raise ValueError(
            f"`slot_order` must be one of {list(SLOT_ORDERS)}, got {order!r}."
        )
    return order


def normalize_video_layout(
    *,
    seq_len: int,
    tokens_per_frame: int,
    register_layout: Optional[Mapping[str, object]] = None,
) -> VideoLayout:
    """Return a validated C/R/D/F layout for a video token sequence."""
    seq_len = int(seq_len)
    tokens_per_frame = int(tokens_per_frame)
    if seq_len <= 0:
        raise ValueError(f"`seq_len` must be positive, got {seq_len}.")
    if tokens_per_frame <= 0:
        raise ValueError(f"`tokens_per_frame` must be positive, got {tokens_per_frame}.")

    if register_layout is None:
        c_len = min(tokens_per_frame, seq_len)
        layout = {"c_len": c_len, "r_len": 0, "d_len": 0, "f_len": seq_len - c_len}
    else:
        missing = [f"{name.lower()}_len" for name in SLOT_GROUPS if f"{name.lower()}_len" not in register_layout]
        if missing:
            raise ValueError(f"Register layout is missing keys: {missing}.")
        layout = {f"{name.lower()}_len": int(register_layout[f"{name.lower()}_len"]) for name in SLOT_GROUPS}
        order = _slot_order(register_layout)
        if "slot_order" in register_layout:
            layout["slot_order"] = order

    lengths = [int(layout[f"{name.lower()}_len"]) for name in SLOT_GROUPS]
    if any(value < 0 for value in lengths):
        raise ValueError(f"Video slot lengths must be non-negative, got {layout}.")
    if sum(lengths) != seq_len:
        raise ValueError(f"C/R/D/F layout {layout} does not sum to seq_len={seq_len}.")
    if int(layout["c_len"]) <= 0:
        raise ValueError(f"Video layout must contain current-frame C tokens, got {layout}.")
    return layout


def video_slot_slices(layout: Mapping[str, object]) -> dict[str, slice]:
    """Convert validated C/R/D/F lengths to contiguous sequence slices."""
    offset = 0
    slices: dict[str, slice] = {}
    for name in _slot_order(layout):
        length = int(layout[f"{name.lower()}_len"])
        slices[name] = slice(offset, offset + length)
        offset += length
    return slices
