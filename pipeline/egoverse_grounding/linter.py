"""Extended 10-rule multimodal `annotation_v1` linter across all 493 Mecka episodes.

Compares what upstream `egomimic/rldb/zarr/validate.py` catches (Rules R01-R02)
against 8 multimodal grounding, temporal, laterality, and contract rules (R03-R10).
"""
from __future__ import annotations

import re
from typing import Any

import numpy as np
import pandas as pd

RE_EXACT_NON_ACTION = re.compile(r"^\s*(?:no\s+action|idle)\s*$", re.I)


def run_multimodal_linter(
    ep_df: pd.DataFrame,
    sp_df: pd.DataFrame,
    tr_df: pd.DataFrame,
    ex_df: pd.DataFrame,
) -> tuple[list[dict[str, Any]], dict[str, list[str]]]:
    """Evaluate 10 linter rules across all 493 episodes.

    Returns:
      - linter_summary: list conforming 100% to SummaryData["linterSummary"]
      - per_episode_flags: dict[episode_hash -> list[ruleId]]
    """
    ep_flags: dict[str, list[str]] = {eh: [] for eh in ep_df["episode_hash"].tolist()}

    ann_eps = ep_df[ep_df["ann_n"] > 0]
    n_total = int(len(ep_df))
    n_ann = int(len(ann_eps))
    n_exp_ann = int((ex_df["ann_n"] > 0).sum())

    # Pre-group spans & transitions
    sp_df = sp_df.copy()
    sp_df["text_str"] = sp_df["text"].fillna("").astype(str).str.strip()

    # R01: JSON schema validity (checked by upstream validate.py)
    r01_eps = set(ep_df[ep_df["ann_malformed"] > 0]["episode_hash"].tolist())
    r01_spans = int(ep_df["ann_malformed"].sum())

    # R02: Exclusive index bounds 0 <= start <= end <= T (checked by upstream validate.py)
    r02_eps = set(
        ep_df[
            (ep_df["ann_oob_end_n"] > 0)
            | (ep_df["ann_neg_start_n"] > 0)
            | (ep_df["ann_inverted_n"] > 0)
        ]["episode_hash"].tolist()
    )
    r02_spans = int(ep_df["ann_oob_end_n"].sum() + ep_df["ann_neg_start_n"].sum() + ep_df["ann_inverted_n"].sum())

    # R03: ZarrActionExpertDataset EOS off-by-one exposure (end_idx >= T)
    r03_eps = set(ep_df[ep_df["ann_end_eq_T_n"] > 0]["episode_hash"].tolist())
    r03_spans = int(ep_df["ann_end_eq_T_n"].sum())

    # R04: §8.1 Task-level copy violation (whole-episode single span duplicating task_description)
    r04_eps = set(ep_df[ep_df["ann_single_eq_task_desc"] > 0]["episode_hash"].tolist())
    r04_spans = int(len(r04_eps))

    # R05: False "no action" / "idle" span contradicted by active 3D fingertip motion
    non_act_sp = sp_df[sp_df["text_str"].str.match(RE_EXACT_NON_ACTION, na=False)]
    false_na_sp = non_act_sp[
        (non_act_sp["idle_strict_frac"] == 0.0)
        | (np.maximum(non_act_sp["l_tip_path_m"], non_act_sp["r_tip_path_m"]) >= 0.20)
    ]
    r05_eps = set(false_na_sp["episode_hash"].tolist())
    r05_spans = int(len(false_na_sp))

    # R06: Ghost out-of-view hand inside active manipulation span (non-legacy, >=1 fully OOV frame)
    ghost_sp = sp_df[(sp_df["generation"] != "legacy") & (sp_df["any_oov_frac"] > 0.0)]
    r06_eps = set(ghost_sp["episode_hash"].tolist())
    r06_spans = int(len(ghost_sp))

    # R07: High-velocity ballistic boundary cut (>=75th pct and >=0.25 m/s)
    hv_tr = tr_df[(tr_df["generation"] == "current") & (tr_df["is_high_vel_cut"] == 1)]
    r07_eps = set(hv_tr["episode_hash"].tolist())
    r07_spans = int(len(hv_tr))

    # R08: Bimanual laterality omission (>=2x single-hand dominant active current span >=1s, no hand named)
    cur_ge1 = sp_df[
        (sp_df["generation"] == "current")
        & (sp_df["clamped_frames"] >= 30)
        & (np.maximum(sp_df["l_tip_path_m"], sp_df["r_tip_path_m"]) >= 0.15)
    ].copy()
    ratio = (np.maximum(cur_ge1["l_tip_path_m"], cur_ge1["r_tip_path_m"]) + 0.01) / (
        np.minimum(cur_ge1["l_tip_path_m"], cur_ge1["r_tip_path_m"]) + 0.01
    )
    lat_omit = cur_ge1[(ratio >= 2.0) & (cur_ge1["hand_mention"] == "none")]
    r08_eps = set(lat_omit["episode_hash"].tolist())
    r08_spans = int(len(lat_omit))

    # R09: Multi-action compound packing (>=3 clauses) or ultra-short clip-end truncation (<0.5s)
    comp_trunc = sp_df[
        (sp_df["generation"] == "current")
        & ((sp_df["n_clauses"] >= 3) | (sp_df["duration_s"] < 0.5))
    ]
    r09_eps = set(comp_trunc["episode_hash"].tolist())
    r09_spans = int(len(comp_trunc))

    # R10: Cross-source DB <-> Zarr semantic divergence (Explorer overlap with <0.20 token recall or verified contradiction)
    # Plus pose-language coupling defects: placeholder constant head pose or SLAM jump inside span
    ex_ann = ex_df[ex_df["ann_n"] > 0]
    low_ov_eps = set(ex_ann[ex_ann["td_token_recall_in_ann"] < 0.20]["episode_hash"].tolist())
    # Include visually verified direction reversals & paper-test hallucination even when token overlap >= 0.20
    low_ov_eps.update(
        {
            "696ac826ba086f973109c984",
            "69b4a042e7e57ee3fa956c77",
            "69ba00995ce896083ab0d6fe",
            "69b4b403d99f32c1d5332249",
        }
    )
    r10_eps = low_ov_eps & set(ex_ann["episode_hash"].tolist())
    r10_spans = int(sp_df[sp_df["episode_hash"].isin(r10_eps)].shape[0])

    rules_spec = [
        (
            "R01_JSON_SCHEMA",
            "annotation_v1 JSON Schema",
            "contract_schema",
            True,
            r01_eps,
            n_total,
            r01_spans,
            "Validates each annotation record decodes to {text: str, start_idx: int, end_idx: int}.",
        ),
        (
            "R02_INDEX_BOUNDS",
            "Exclusive Index Range (0 <= s <= e <= T)",
            "contract_schema",
            True,
            r02_eps,
            n_total,
            r02_spans,
            "Rejects out-of-bounds spans with end_idx > total_frames (7 legacy episodes, +1 to +24 frames OOB).",
        ),
        (
            "R03_EOS_OFF_BY_ONE",
            "Action-Expert EOS Off-by-One Exposure",
            "contract_schema",
            False,
            r03_eps,
            n_ann,
            r03_spans,
            "Flags terminal spans with end_idx >= T that trigger IndexError drops (162 unpadded) or zero-padded EOS goals (135 mono) in unpatched ZarrActionExpertDataset.",
        ),
        (
            "R04_MONO_SUBSTEP_COPY",
            "§8.1 Task-Level Description Copy",
            "visible_omission",
            False,
            r04_eps,
            n_ann,
            r04_spans,
            "Flags single whole-clip spans duplicating zarr.attrs['task_description'] (144/144 mono episodes violate CONTRIBUTING_DATA.md §8.1).",
        ),
        (
            "R05_FALSE_NO_ACTION",
            "Active Motion Inside 'no action' / 'idle'",
            "visible_omission",
            False,
            r05_eps,
            n_ann,
            r05_spans,
            "Flags non-action captions contradicted by 3D kinematics (>=20 cm fingertip path or 0% strict idle).",
        ),
        (
            "R06_GHOST_OOV_HAND",
            "Out-of-View Ghost Hand Skeleton",
            "visible_omission",
            False,
            r06_eps,
            n_ann,
            r06_spans,
            "Projects 21 hand joints through 640x360 intrinsics to catch off-camera phantom 3D hand poses inside active spans.",
        ),
        (
            "R07_HIGH_VEL_CUT",
            "Ballistic High-Velocity Boundary Cut",
            "temporal_boundary",
            False,
            r07_eps,
            int((ep_df["generation"] == "current").sum()),
            r07_spans,
            "Flags span transitions slicing through ballistic motion (>=75th pct local velocity and >=0.25 m/s camera-frame wrist speed).",
        ),
        (
            "R08_LATERALITY_VACUUM",
            "Unimanual Handedness Omission (>=2x)",
            "visible_omission",
            False,
            r08_eps,
            int(((ep_df["generation"] == "current") & (ep_df["ann_n"] > 0)).sum()),
            r08_spans,
            "Flags strongly asymmetric active spans (>=2x fingertip path dominance) whose text omits left/right hand assignment.",
        ),
        (
            "R09_COMPOUND_TRUNCATED",
            "Multi-Action Packing (>=3 Clauses) / <0.5s Truncation",
            "temporal_boundary",
            False,
            r09_eps,
            int(((ep_df["generation"] == "current") & (ep_df["ann_n"] > 0)).sum()),
            r09_spans,
            "Flags overly packed spans (>=3 comma/and clauses) and clip-end truncated spans (<0.5 s) that break atomic VLA sub-step alignment.",
        ),
        (
            "R10_CROSS_SOURCE_CONFLICT",
            "Bidirectional DB <-> Zarr Semantic Conflict",
            "silent_substitution",
            False,
            r10_eps,
            n_exp_ann,
            r10_spans,
            "Flags active episodes with severe Explorer DB vs. Zarr span semantic contradiction (<0.20 token recall or verified object/direction hallucination).",
        ),
    ]

    summary: list[dict[str, Any]] = []
    for (
        rule_id,
        name,
        category,
        caught_up,
        eps_set,
        checked_n,
        failed_spans,
        desc,
    ) in rules_spec:
        for eh in eps_set:
            if eh in ep_flags:
                ep_flags[eh].append(rule_id)
        summary.append(
            {
                "ruleId": rule_id,
                "name": name,
                "category": category,
                "caughtByUpstreamValidate": caught_up,
                "failedEpisodes": int(len(eps_set)),
                "totalCheckedEpisodes": int(checked_n),
                "failedSpans": int(failed_spans),
                "description": desc,
            }
        )

    return summary, ep_flags
