"""Tests for 3D laterality classification, caption enrichment, and 10-rule multimodal linter."""
from __future__ import annotations

import pandas as pd

from egoverse_grounding.laterality import classify_laterality, enrich_caption_with_laterality
from egoverse_grounding.linter import run_multimodal_linter
from egoverse_grounding.paths import MULTIMODAL_DATA_DIR


def test_laterality_all_five_classes():
    cls, ratio = classify_laterality(left_tip_path_m=0.80, right_tip_path_m=0.20)
    assert cls == "left_dominant" and ratio >= 3.5

    cls, ratio = classify_laterality(left_tip_path_m=0.15, right_tip_path_m=0.75)
    assert cls == "right_dominant" and ratio >= 4.0

    cls, ratio = classify_laterality(left_tip_path_m=0.60, right_tip_path_m=0.55)
    assert cls == "bimanual" and ratio < 2.0

    cls, _ = classify_laterality(left_tip_path_m=0.60, right_tip_path_m=0.90, right_oov_frac=0.52)
    assert cls == "ghost_oov"

    cls, _ = classify_laterality(left_tip_path_m=0.08, right_tip_path_m=0.06, strict_idle_frac=0.95)
    assert cls == "near_static"


def test_caption_enrichment_preserves_objects_and_flags_false_no_action():
    e1 = enrich_caption_with_laterality("pick up plug from tray", "left_dominant", 0.85, 0.05)
    assert e1 == "pick up plug from tray with left hand"

    e2 = enrich_caption_with_laterality("NO ACTION", "right_dominant", 0.95, 1.99)
    assert "RELABEL REQUIRED" in e2 and "right hand" in e2

    e3 = enrich_caption_with_laterality(
        "place screwdriver on table", "ghost_oov", 0.40, 0.90, left_oov_frac=0.0, right_oov_frac=0.76
    )
    assert "left hand" in e3 and "76% OOV" in e3

    # Existing explicit hand mentions are never duplicated
    e4 = enrich_caption_with_laterality("place cap on right hand", "right_dominant", 0.2, 0.8)
    assert e4 == "place cap on right hand"


def test_multimodal_linter_10_rules_vs_upstream_validate():
    ep_df = pd.read_csv(MULTIMODAL_DATA_DIR / "episodes_annotation_summary.csv")
    sp_df = pd.read_csv(MULTIMODAL_DATA_DIR / "spans_detailed.csv")
    tr_df = pd.read_csv(MULTIMODAL_DATA_DIR / "transitions_detailed.csv")
    ex_df = pd.read_csv(MULTIMODAL_DATA_DIR / "explorer_overlap.csv")

    rules, ep_flags = run_multimodal_linter(ep_df, sp_df, tr_df, ex_df)
    assert len(rules) == 10
    assert len(ep_flags) == 493

    caught_upstream = [r for r in rules if r["caughtByUpstreamValidate"]]
    caught_only_by_us = [r for r in rules if not r["caughtByUpstreamValidate"]]
    assert len(caught_upstream) == 2
    assert len(caught_only_by_us) == 8

    by_id = {r["ruleId"]: r for r in rules}
    assert by_id["R02_INDEX_BOUNDS"]["failedEpisodes"] == 7
    assert by_id["R03_EOS_OFF_BY_ONE"]["failedEpisodes"] == 306
    assert by_id["R04_MONO_SUBSTEP_COPY"]["failedEpisodes"] == 144
    assert by_id["R06_GHOST_OOV_HAND"]["failedSpans"] == 39
    assert by_id["R07_HIGH_VEL_CUT"]["failedSpans"] == 387
    assert by_id["R08_LATERALITY_VACUUM"]["failedSpans"] == 621
