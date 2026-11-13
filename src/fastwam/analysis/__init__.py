"""Frozen-feature analysis utilities for FastWAM.

NumPy-only atlas tooling must remain importable on analysis hosts without the
model runtime, so torch-backed hooks are loaded lazily.
"""

from .matched_grid import audit_matched_grid, transition_descriptor
from .semantics_gate import evaluate_semantics_gate

__all__ = [
    "SlotCacheOverride",
    "VideoFeatureProbe",
    "apply_slot_cache_overrides",
    "audit_matched_grid",
    "transition_descriptor",
    "evaluate_semantics_gate",
]


def __getattr__(name: str):
    if name in {"SlotCacheOverride", "apply_slot_cache_overrides"}:
        from .cache_override import SlotCacheOverride, apply_slot_cache_overrides

        return {"SlotCacheOverride": SlotCacheOverride, "apply_slot_cache_overrides": apply_slot_cache_overrides}[name]
    if name == "VideoFeatureProbe":
        from .feature_probe import VideoFeatureProbe

        return VideoFeatureProbe
    raise AttributeError(name)
