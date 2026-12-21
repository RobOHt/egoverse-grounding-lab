"""3D-grounded bimanual handedness attribution & Concept x Mecka style enrichment.

Classifies each span into:
  - "left_dominant"  : left tip path >= 2x right tip path (and left active, not OOV)
  - "right_dominant" : right tip path >= 2x left tip path (and right active, not OOV)
  - "bimanual"       : both hands active within < 2x ratio
  - "ghost_oov"      : either hand projects fully out of the 640x360 frame for >= 15% of span
  - "near_static"    : max fingertip camera path < 0.15 m or strict_idle >= 0.80

Synthesizes enriched `hand-action-object` captions following Concept x Mecka Fig. 1
without fabricating unseen objects or contradicting existing hand mentions.
"""
from __future__ import annotations

import re

RE_EXPLICIT_HAND = re.compile(
    r"\b(?:left\s+hand|right\s+hand|both\s+hands?|with\s+both|left\s+arm|right\s+arm)\b",
    re.I,
)
RE_NON_ACTION = re.compile(r"^\s*(?:no\s+action|idle)\s*$", re.I)


def classify_laterality(
    left_tip_path_m: float,
    right_tip_path_m: float,
    left_oov_frac: float = 0.0,
    right_oov_frac: float = 0.0,
    strict_idle_frac: float = 0.0,
    dominance_ratio: float = 2.0,
) -> tuple[str, float]:
    """Return (lateralityClass, lateralityRatio >= 1.0)."""
    eps = 0.01
    hi = max(left_tip_path_m, right_tip_path_m)
    lo = min(left_tip_path_m, right_tip_path_m)
    ratio = round((hi + eps) / (lo + eps), 3)

    if max(left_oov_frac, right_oov_frac) >= 0.15:
        return "ghost_oov", ratio

    if hi < 0.15 or strict_idle_frac >= 0.80:
        return "near_static", ratio

    if ratio >= dominance_ratio:
        if right_tip_path_m >= left_tip_path_m:
            return "right_dominant", ratio
        return "left_dominant", ratio

    return "bimanual", ratio


def enrich_caption_with_laterality(
    text: str,
    laterality_class: str,
    left_tip_path_m: float,
    right_tip_path_m: float,
    left_oov_frac: float = 0.0,
    right_oov_frac: float = 0.0,
) -> str:
    """Enrich an annotation caption with 3D-grounded handedness without fabricating objects."""
    clean = text.strip()
    if not clean:
        return clean

    if RE_NON_ACTION.match(clean):
        if max(left_tip_path_m, right_tip_path_m) >= 0.20:
            dom = "right hand" if right_tip_path_m >= left_tip_path_m else "left hand"
            return f"[RELABEL REQUIRED: active {dom} motion ({max(left_tip_path_m, right_tip_path_m):.2f} m tip path) contradicts '{clean}']"
        return "keep both hands still"

    if RE_EXPLICIT_HAND.search(clean):
        return clean

    if laterality_class == "ghost_oov":
        oov_side = "right" if right_oov_frac >= left_oov_frac else "left"
        vis_side = "left" if oov_side == "right" else "right"
        oov_pct = int(round(max(left_oov_frac, right_oov_frac) * 100))
        return f"{clean} with {vis_side} hand [{oov_side} hand {oov_pct}% OOV — mask ghost pose]"

    if laterality_class == "left_dominant":
        if right_tip_path_m >= 0.10:
            return f"{clean} with left hand (right hand stabilizing)"
        return f"{clean} with left hand"

    if laterality_class == "right_dominant":
        if left_tip_path_m >= 0.10:
            return f"{clean} with right hand (left hand stabilizing)"
        return f"{clean} with right hand"

    if laterality_class == "near_static":
        return f"{clean} (fine micro-motion / steady hold)"

    return f"{clean} with both hands"
