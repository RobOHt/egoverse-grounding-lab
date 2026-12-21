"""Master reproducible entrypoint for EgoVerse Grounding Lab.

Generates all verified JSON/JSONL artifacts in `web/public/data/` and clean
480x270 skeleton-overlaid JPEG frames in `web/public/frames/`:
  1. web/public/data/summary.json
  2. web/public/data/episodes.json
  3. web/public/data/cases.json
  4. web/public/data/benchmark.json
  5. web/public/data/dpo_pairs.json  (+ dpo_pairs.jsonl)
  6. web/public/data/patch.json
  7. web/public/frames/*.jpg

Requires `pipeline/cache/siglip_scores.json` (produced by `vlm_scorer.py` under
the PyTorch/SigLIP env) and runs under the Zarr/PyAV/OpenCV Python 3.13 venv.
"""
from __future__ import annotations

import datetime
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .boundary_snapper import run_corpus_boundary_analysis
from .cases_builder import build_episodes_table, build_featured_cases
from .eos_loader_repro import probe_zarr_eos
from .linter import run_multimodal_linter
from .paths import (
    CACHE_DIR,
    DATA_OUT_DIR,
    FRAMES_OUT_DIR,
    MULTIMODAL_DATA_DIR,
    PATCHES_DIR,
    ensure_output_dirs,
    find_zarr,
)
from .verifier_benchmark import build_benchmark_and_dpo


def _write_json(path: Path, payload: Any) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)


def build_patch_json(pytest_summary: dict[str, Any] | None = None) -> dict[str, Any]:
    """Build patch.json with the real unified diff + live Zarr store EOS probes."""
    patch_file = PATCHES_DIR / "zarr_action_expert_eos_fix.patch"
    unified_diff = patch_file.read_text(encoding="utf-8")

    probe_specs = [
        ("696ac826ba086f973109c984", "current", "IndexError -> silent frame drop"),
        ("6a118f8400bd52fce52cb904", "mono", "Silent all-zero padded EOS goal"),
        ("69b92dedfe5dea81e8054629", "current", "Next-span EOS caption leak"),
        ("69b1c3d03780875f4907ba3c", "current", "IndexError -> silent frame drop"),
    ]
    live_probes: list[dict[str, Any]] = []
    for eh, gen, bug_mode in probe_specs:
        pr = probe_zarr_eos(find_zarr(eh))
        if bug_mode == "Next-span EOS caption leak" and pr["interior_leak_example"] is not None:
            lk = pr["interior_leak_example"]
            unp_beh = (
                f"At boundary f={lk['boundaryFrame']}: _annotation_text_for_frame({lk['boundaryFrame']}) "
                f"returns next span '{lk['unpatchedEosText']}' instead of current span '{lk['spanText']}'."
            )
            pat_beh = (
                f"At inclusive eos={lk['boundaryFrame'] - 1}: _annotation_text_for_frame({lk['boundaryFrame'] - 1}) "
                f"correctly returns '{lk['patchedEosText']}'."
            )
            rec = 0
        else:
            unp_beh = pr["unpatched_result"]
            pat_beh = pr["patched_result"]
            rec = int(pr["frames_recovered"])

        live_probes.append(
            {
                "episodeHash": eh,
                "generation": gen,
                "totalFrames": int(pr["total_frames"]),
                "arrayLength": int(pr["array_length"]),
                "spanCount": int(pr["span_count"]),
                "bugMode": bug_mode,
                "unpatchedBehavior": unp_beh,
                "patchedBehavior": pat_beh,
                "framesRecovered": rec,
            }
        )

    if pytest_summary is None:
        pytest_summary = {"passed": 0, "failed": 0, "cases": []}

    return {
        "repo": "GaTech-RL2/EgoVerse",
        "baseCommit": "9a4194b",
        "targetFile": "egomimic/rldb/zarr/zarr_dataset_action_expert.py",
        "patchFile": "patches/zarr_action_expert_eos_fix.patch",
        "unifiedDiff": unified_diff,
        "pytestSummary": pytest_summary,
        "liveProbes": live_probes,
    }


def run_all() -> None:
    t0 = time.time()
    ensure_output_dirs()

    cache_path = CACHE_DIR / "siglip_scores.json"
    if not cache_path.is_file():
        raise FileNotFoundError(
            f"Missing {cache_path}. Run `python -m egoverse_grounding.vlm_scorer` under the PyTorch env first."
        )
    with open(cache_path, "r", encoding="utf-8") as f:
        vlm_cache = json.load(f)

    ep_df = pd.read_csv(MULTIMODAL_DATA_DIR / "episodes_annotation_summary.csv")
    sp_df = pd.read_csv(MULTIMODAL_DATA_DIR / "spans_detailed.csv")
    tr_df = pd.read_csv(MULTIMODAL_DATA_DIR / "transitions_detailed.csv")
    ex_df = pd.read_csv(MULTIMODAL_DATA_DIR / "explorer_overlap.csv")

    print("[run_all] 1/5 Running corpus-wide kinematics boundary snapper (W=0.25..1.5s)...", flush=True)
    boundary_inversion = run_corpus_boundary_analysis(ep_df, tr_df)

    print("[run_all] 2/5 Running 10-rule multimodal annotation_v1 linter...", flush=True)
    linter_summary, per_ep_flags = run_multimodal_linter(ep_df, sp_df, tr_df, ex_df)

    print("[run_all] 3/5 Building 493-episode table & 16 featured deep-dive cases + frames...", flush=True)
    episodes_rows = build_episodes_table(ep_df, sp_df, tr_df, ex_df, per_ep_flags, vlm_cache)
    cases_rows = build_featured_cases(ep_df, sp_df, ex_df, vlm_cache)

    print("[run_all] 4/5 Building 6-defect verifier benchmark, 14 adjudicator items & DPO pairs...", flush=True)
    benchmark_data, dpo_dataset = build_benchmark_and_dpo(ep_df, sp_df, tr_df, ex_df, vlm_cache)

    print("[run_all] 5/5 Assembling summary.json & patch.json...", flush=True)
    # Exact corpus & laterality & EOS & no-action stats computed directly from the tables
    sp_df["text_str"] = sp_df["text"].fillna("").astype(str).str.strip()
    cur_ge1 = sp_df[
        (sp_df["generation"] == "current")
        & (sp_df["clamped_frames"] >= 30)
        & (np.maximum(sp_df["l_tip_path_m"], sp_df["r_tip_path_m"]) >= 0.15)
    ].copy()
    ratio = (np.maximum(cur_ge1["l_tip_path_m"], cur_ge1["r_tip_path_m"]) + 0.01) / (
        np.minimum(cur_ge1["l_tip_path_m"], cur_ge1["r_tip_path_m"]) + 0.01
    )
    dom_hand = np.where(cur_ge1["r_tip_path_m"] >= cur_ge1["l_tip_path_m"], "right", "left")
    n_ca = int(len(cur_ge1))
    dom2x_n = int((ratio >= 2.0).sum())
    dom3x_n = int((ratio >= 3.0).sum())
    dom5x_n = int((ratio >= 5.0).sum())
    left_2x = int(((ratio >= 2.0) & (dom_hand == "left")).sum())
    right_2x = int(((ratio >= 2.0) & (dom_hand == "right")).sum())
    bimanual_n = int((ratio < 2.0).sum())
    ghost_oov_n = int(((sp_df["generation"] != "legacy") & (sp_df["any_oov_frac"] > 0.0)).sum())
    near_static_n = int(
        (
            (sp_df["generation"] == "current")
            & (
                (np.maximum(sp_df["l_tip_path_m"], sp_df["r_tip_path_m"]) < 0.15)
                | (sp_df["idle_strict_frac"] >= 0.80)
            )
        ).sum()
    )
    exp_hand_n = int((sp_df["hand_mention"] != "none").sum())

    # Exact EOS exposure counts
    ann_rows = [r for r in episodes_rows if r["spanCount"] > 0]
    unpadded_ann = [r for r in ann_rows if r["generation"] != "mono"]
    unpadded_aff = [r for r in unpadded_ann if r["eosBugStatus"] in ("index_error_drop", "oob_legacy")]
    mono_rows = [r for r in episodes_rows if r["generation"] == "mono"]
    mono_zero_eos = [r for r in mono_rows if r["eosBugStatus"] == "zero_padded_eos"]
    dropped_cur_frames = int(
        sp_df[(sp_df["generation"] == "current") & (sp_df["end_idx"] >= sp_df["T"])]["clamped_frames"].sum()
    )
    total_cur_frames = int(sp_df[sp_df["generation"] == "current"]["clamped_frames"].sum())

    # Exact non-action audit
    na_exact = sp_df[sp_df["text_str"].str.match(r"^\s*(?:no\s+action|idle)\s*$", case=False, na=False)]
    na_max_tip = np.maximum(na_exact["l_tip_path_m"], na_exact["r_tip_path_m"])
    na_max_p90 = np.maximum(na_exact["l_vc_p90"], na_exact["r_vc_p90"])

    summary_data = {
        "generatedAt": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "corpus": {
            "totalEpisodes": int(len(ep_df)),
            "annotatedEpisodes": int((ep_df["ann_n"] > 0).sum()),
            "emptyEpisodes": int((ep_df["ann_n"] == 0).sum()),
            "totalSpans": int(len(sp_df)),
            "contiguousTransitions": int(len(tr_df)),
            "currentTransitions": int((tr_df["generation"] == "current").sum()),
            "localMp4Matched": int((ep_df["has_mp4"] == 1).sum()),
            "localMp4Annotated": int(((ep_df["has_mp4"] == 1) & (ep_df["ann_n"] > 0)).sum()),
            "explorerMatchedAnnotated": int((ex_df["ann_n"] > 0).sum()),
            "meckaDbAnnotatedShare": "23,289 / 23,289 (100%)",
        },
        "boundaryInversion": boundary_inversion,
        "laterality": {
            "totalSpans": int(len(sp_df)),
            "explicitHandMentions": exp_hand_n,
            "explicitHandPct": round(exp_hand_n / max(1, len(sp_df)), 6),
            "activeCurrentSpans": n_ca,
            "dominant2xCount": dom2x_n,
            "dominant2xPct": round(dom2x_n / max(1, n_ca), 4),
            "dominant3xCount": dom3x_n,
            "dominant3xPct": round(dom3x_n / max(1, n_ca), 4),
            "dominant5xCount": dom5x_n,
            "dominant5xPct": round(dom5x_n / max(1, n_ca), 4),
            "leftDominant2x": left_2x,
            "rightDominant2x": right_2x,
            "bimanualCount": bimanual_n,
            "ghostOovSpans": ghost_oov_n,
            "nearStaticSpans": near_static_n,
        },
        "eosBug": {
            "affectedAnnotatedEps": int((ep_df["ann_end_eq_T_n"] > 0).sum()),
            "totalAnnotatedEps": int(len(ann_rows)),
            "unpaddedAffectedEps": int(len(unpadded_aff)),
            "unpaddedTotalEps": int(len(unpadded_ann)),
            "droppedCurrentFrames": dropped_cur_frames,
            "totalCurrentAnnotatedFrames": total_cur_frames,
            "droppedCurrentPct": round(dropped_cur_frames / max(1, total_cur_frames), 4),
            "paddedMonoZeroEosEps": int(len(mono_zero_eos)),
            "totalMonoEps": int(len(mono_rows)),
            "interiorCaptionLeaks": int(len(tr_df)),
        },
        "noActionAudit": {
            "totalSpans": int(len(na_exact)),
            "zeroIdleCount": int((na_exact["idle_strict_frac"] == 0.0).sum()),
            "over20cmPathCount": int((na_max_tip >= 0.20).sum()),
            "medianTipPathM": round(float(np.median(na_max_tip)), 3),
            "medianP90SpeedMs": round(float(np.median(na_max_p90)), 3),
        },
        "linterSummary": linter_summary,
        "vlmModel": {
            "modelId": str(vlm_cache["model_id"]),
            "episodesScored": int(vlm_cache["episodes_scored"]),
            "framesScored": int(vlm_cache["frames_scored"]),
            "device": str(vlm_cache["device"]),
        },
        "conceptContext": {
            "meckaOverallPct": 79.5,
            "astraMaxOverallPct": 43.5,
            "productionTargetPct": 95.0,
            "categories": [
                {"label": "No missing action", "meckaErrorFreePct": 93.0, "astraErrorFreePct": 93.0, "meckaErrorPct": 7.0},
                {"label": "Correct action", "meckaErrorFreePct": 94.0, "astraErrorFreePct": 71.5, "meckaErrorPct": 6.0},
                {"label": "Correct object", "meckaErrorFreePct": 95.0, "astraErrorFreePct": 92.0, "meckaErrorPct": 5.0},
                {"label": "No added action", "meckaErrorFreePct": 96.5, "astraErrorFreePct": 89.5, "meckaErrorPct": 3.5},
                {"label": "Correct hand", "meckaErrorFreePct": 99.0, "astraErrorFreePct": 95.5, "meckaErrorPct": 1.0},
            ],
        },
    }

    patch_data = build_patch_json()

    _write_json(DATA_OUT_DIR / "summary.json", summary_data)
    _write_json(DATA_OUT_DIR / "episodes.json", episodes_rows)
    _write_json(DATA_OUT_DIR / "cases.json", cases_rows)
    _write_json(DATA_OUT_DIR / "benchmark.json", benchmark_data)
    _write_json(DATA_OUT_DIR / "dpo_pairs.json", dpo_dataset)
    _write_json(DATA_OUT_DIR / "patch.json", patch_data)

    frames_bytes = sum(p.stat().st_size for p in FRAMES_OUT_DIR.glob("*.jpg"))
    print(
        f"[run_all] DONE in {time.time() - t0:.1f}s | 6 JSON + 1 JSONL written | "
        f"{len(list(FRAMES_OUT_DIR.glob('*.jpg')))} frames ({frames_bytes / 1e6:.2f} MB)",
        flush=True,
    )


if __name__ == "__main__":
    run_all()
