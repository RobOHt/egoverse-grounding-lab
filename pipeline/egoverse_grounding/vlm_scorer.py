"""Real PyTorch SigLIP (`google/siglip-base-patch16-224`) multimodal frame-text scorer.

Run with `C:\\Users\\robin\\anaconda3\\envs\\ai\\python.exe`.
Loads real local Mecka preview MP4 frames via OpenCV/PIL, computes L2-normalized
SigLIP image & text embeddings in batches on CPU (or CUDA if available), and
caches all per-frame, per-span, DB-vs-Zarr, cross-episode hard-negative,
direction-reversal, and handedness probe similarities to `pipeline/cache/siglip_scores.json`.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any

# Allow project-local sentencepiece (never modifies existing external venvs)
_LOCAL_PYDEPS = Path(__file__).resolve().parents[1] / ".pydeps_py311"
if _LOCAL_PYDEPS.is_dir() and str(_LOCAL_PYDEPS) not in sys.path:
    sys.path.insert(0, str(_LOCAL_PYDEPS))

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image

from .paths import CACHE_DIR, MULTIMODAL_DATA_DIR, ensure_output_dirs, find_mp4

PRIMARY_MODEL_ID = "google/siglip-base-patch16-224"
FALLBACK_MODEL_ID = "openai/clip-vit-base-patch32"

# Direction-reversal transport probes (verified ground-truth forward vs reversed prompt)
DIRECTION_PROBES: dict[str, dict[str, str]] = {
    "696ac826ba086f973109c984": {
        "forward": "scooping white powder from a plastic container into a small clear plastic bag",
        "reverse": "pouring white powder from a small clear plastic bag into a plastic container",
    },
    "69b4a042e7e57ee3fa956c77": {
        "forward": "moving small colored beads from a plastic container onto a patterned mat",
        "reverse": "moving small colored beads from a patterned mat into a plastic container",
    },
    "696d9ebe92f396e3ef80848b": {
        "forward": "picking up lollipops from a black tray and placing them into a white basket",
        "reverse": "picking up lollipops from a white basket and placing them onto a black tray",
    },
    "693a31efb74aa07c3c24e56a": {
        "forward": "scooping coffee beans from a wooden tray into a black bowl",
        "reverse": "pouring coffee beans from a black bowl into a wooden tray",
    },
    "696baeb879188f9419302990": {
        "forward": "filling small clear plastic cups with crispy snacks from a large container",
        "reverse": "emptying crispy snacks from small clear plastic cups into a large container",
    },
    "69b4bee26e1591125967e8aa": {
        "forward": "pouring liquid from a graduated measuring cylinder into a glass beaker",
        "reverse": "pouring liquid from a glass beaker into a graduated measuring cylinder",
    },
}

# Exact keyframes to guarantee inclusion for our 15 MP4-backed featured cases
FEATURED_EXTRA_FRAMES: dict[str, list[int]] = {
    "69b92dedfe5dea81e8054629": [350, 1650, 1680, 1695, 1952, 2000],
    "696ac826ba086f973109c984": [300, 1200, 1800, 1876, 1945, 2045],
    "6972c57bf759c9e8c92a617d": [600, 2420, 2450, 2475],
    "69716a85a3492b577d5cab5a": [1450, 1500, 1550, 1635, 1665],
    "696d980fd1d395fa4960af68": [462, 485, 510, 535],
    "69b5685bc4d1de4eaf0d3035": [200, 900, 1600, 2400],
    "69b1c3d03780875f4907ba3c": [150, 450, 750, 1050],
    "696e88c5f30588a493c07e62": [200, 1000, 1800, 2600],
    "696baeb879188f9419302990": [150, 700, 1400, 2000],
    "69b4a042e7e57ee3fa956c77": [200, 700, 1300, 2000],
    "69ba00995ce896083ab0d6fe": [600, 1500, 2400, 2745],
    "69b4b403d99f32c1d5332249": [300, 900, 1500, 2100],
    "69b5336c9e5d189b4aae8437": [350, 640, 655, 670],
    "696be4428318b8ceb8224a93": [100, 1100, 1546, 2150],
    "696b4ac628ab12fee3734eb3": [2400, 2650, 2664, 2673, 2682],
}


def load_vlm_model() -> tuple[str, Any, Any, str]:
    """Load real SigLIP (primary) or CLIP (fallback) on CUDA/CPU."""
    from transformers import AutoModel, AutoProcessor

    device = "cuda" if torch.cuda.is_available() else "cpu"
    try:
        proc = AutoProcessor.from_pretrained(PRIMARY_MODEL_ID)
        model = AutoModel.from_pretrained(PRIMARY_MODEL_ID).to(device).eval()
        return PRIMARY_MODEL_ID, model, proc, device
    except Exception as exc:
        print(f"[vlm_scorer] SigLIP load failed ({type(exc).__name__}: {exc}); falling back to CLIP", flush=True)
        proc = AutoProcessor.from_pretrained(FALLBACK_MODEL_ID)
        model = AutoModel.from_pretrained(FALLBACK_MODEL_ID).to(device).eval()
        return FALLBACK_MODEL_ID, model, proc, device


def read_mp4_frames(mp4_path: Path, frame_indices: list[int]) -> dict[int, Image.Image]:
    """Decode requested frame indices from an MP4 via fast OpenCV seeking into RGB PIL Images."""
    wanted = sorted(set(int(f) for f in frame_indices if f >= 0))
    if not wanted:
        return {}
    cap = cv2.VideoCapture(str(mp4_path), cv2.CAP_MSMF)
    if not cap.isOpened():
        cap = cv2.VideoCapture(str(mp4_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open MP4: {mp4_path}")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    max_valid = max(0, total - 1) if total > 0 else max(wanted)
    out: dict[int, Image.Image] = {}
    for req_f in wanted:
        target = min(req_f, max_valid)
        cap.set(cv2.CAP_PROP_POS_FRAMES, float(target))
        ret, bgr = cap.read()
        if ret and bgr is not None:
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            out[req_f] = Image.fromarray(rgb)
    cap.release()
    return out


@torch.no_grad()
def encode_images(
    model: Any,
    processor: Any,
    images: list[Image.Image],
    device: str,
    batch_size: int = 16,
) -> np.ndarray:
    """Return L2-normalized float32 image embeddings (N, D)."""
    feats: list[np.ndarray] = []
    for i in range(0, len(images), batch_size):
        batch = images[i : i + batch_size]
        inputs = processor(images=batch, return_tensors="pt").to(device)
        emb = model.get_image_features(**inputs)
        emb = emb / emb.norm(p=2, dim=-1, keepdim=True).clamp(min=1e-8)
        feats.append(emb.cpu().numpy().astype(np.float32))
    return np.concatenate(feats, axis=0) if feats else np.zeros((0, 768), dtype=np.float32)


@torch.no_grad()
def encode_texts(
    model: Any,
    processor: Any,
    texts: list[str],
    model_id: str,
    device: str,
    batch_size: int = 32,
) -> np.ndarray:
    """Return L2-normalized float32 text embeddings (M, D). Uses padding='max_length' for SigLIP."""
    is_siglip = "siglip" in model_id.lower()
    feats: list[np.ndarray] = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        if is_siglip:
            inputs = processor(
                text=batch,
                padding="max_length",
                truncation=True,
                return_tensors="pt",
            ).to(device)
        else:
            inputs = processor(
                text=batch,
                padding=True,
                truncation=True,
                max_length=77,
                return_tensors="pt",
            ).to(device)
        emb = model.get_text_features(**inputs)
        emb = emb / emb.norm(p=2, dim=-1, keepdim=True).clamp(min=1e-8)
        feats.append(emb.cpu().numpy().astype(np.float32))
    return np.concatenate(feats, axis=0) if feats else np.zeros((0, 768), dtype=np.float32)


def run_vlm_scoring(force: bool = False) -> dict[str, Any]:
    """Score all 38 Explorer-matched annotated MP4s + extra featured MP4 cases with real SigLIP."""
    ensure_output_dirs()
    cache_path = CACHE_DIR / "siglip_scores.json"
    if cache_path.is_file() and not force:
        with open(cache_path, "r", encoding="utf-8") as f:
            return json.load(f)

    t0 = time.time()
    ep_df = pd.read_csv(MULTIMODAL_DATA_DIR / "episodes_annotation_summary.csv")
    sp_df = pd.read_csv(MULTIMODAL_DATA_DIR / "spans_detailed.csv")
    ex_df = pd.read_csv(MULTIMODAL_DATA_DIR / "explorer_overlap.csv")

    ex_ann = ex_df[ex_df["ann_n"] > 0].copy()
    ex_map = {row["episode_hash"]: row for _, row in ex_ann.iterrows()}
    ep_map = {row["episode_hash"]: row for _, row in ep_df.iterrows()}

    # Target episode list: all 38 active Explorer-matched annotated + any extra featured MP4s
    target_hashes = list(ex_ann["episode_hash"].tolist())
    for fh in FEATURED_EXTRA_FRAMES:
        if fh not in target_hashes and find_mp4(fh) is not None:
            target_hashes.append(fh)

    print(f"[vlm_scorer] Loading model ({PRIMARY_MODEL_ID})...", flush=True)
    model_id, model, processor, device = load_vlm_model()
    logit_scale = float(model.logit_scale.exp().item()) if hasattr(model, "logit_scale") else 100.0
    logit_bias = float(model.logit_bias.item()) if hasattr(model, "logit_bias") else 0.0
    print(
        f"[vlm_scorer] Loaded {model_id} on {device} (logit_scale={logit_scale:.2f}, logit_bias={logit_bias:.2f})",
        flush=True,
    )

    # Gather frames & metadata per episode
    all_images: list[Image.Image] = []
    frame_meta: list[tuple[str, int]] = []  # (ep_hash, frame_idx)
    ep_spans: dict[str, list[dict[str, Any]]] = {}

    for eh in target_hashes:
        mp4 = find_mp4(eh)
        if mp4 is None:
            continue
        ep_row = ep_map[eh]
        T = int(ep_row["T"])
        # Sample ~10 evenly spaced frames per episode (14 for featured episodes) + exact keyframes
        is_feat = eh in FEATURED_EXTRA_FRAMES
        n_grid = 14 if is_feat else 10
        grid_f = np.linspace(min(30, max(0, T - 1)), max(0, T - 15), n_grid).round().astype(int).tolist()
        req = sorted(set(grid_f + [min(max(0, f), T - 1) for f in FEATURED_EXTRA_FRAMES.get(eh, [])]))
        cached_dir = CACHE_DIR / "vlm_frames"
        decoded: dict[int, Image.Image] = {}
        missing_req: list[int] = []
        for fidx in req:
            cf = cached_dir / f"{eh}_f{fidx}.jpg"
            if cf.is_file():
                decoded[fidx] = Image.open(cf).convert("RGB")
            else:
                missing_req.append(fidx)
        if missing_req:
            decoded.update(read_mp4_frames(mp4, missing_req))
        for fidx in sorted(decoded.keys()):
            all_images.append(decoded[fidx])
            frame_meta.append((eh, fidx))

        sub_sp = sp_df[sp_df["episode_hash"] == eh].sort_values("span_idx")
        ep_spans[eh] = [
            {
                "span_idx": int(r["span_idx"]),
                "start_idx": int(r["start_idx"]),
                "end_idx": int(r["end_idx"]),
                "text": str(r["text"]).strip(),
                "l_tip_path_m": float(r["l_tip_path_m"]),
                "r_tip_path_m": float(r["r_tip_path_m"]),
            }
            for _, r in sub_sp.iterrows()
        ]

    print(f"[vlm_scorer] Encoding {len(all_images)} frames across {len(ep_spans)} episodes...", flush=True)
    img_embs = encode_images(model, processor, all_images, device=device, batch_size=16)

    # Collect all unique texts to encode once
    unique_texts: set[str] = {
        "no action, hands resting completely still with no movement",
        "both hands clearly visible in the center of the camera frame",
        "a hand moving off-screen outside the camera view",
    }
    for eh, sps in ep_spans.items():
        for sp in sps:
            txt = sp["text"]
            if txt:
                unique_texts.add(txt)
                # Also add handedness-swapped texts for strongly unimanual spans (real VLM wrong_hand test!)
                hi = max(sp["l_tip_path_m"], sp["r_tip_path_m"])
                lo = min(sp["l_tip_path_m"], sp["r_tip_path_m"])
                if hi >= 0.25 and (hi + 0.01) / (lo + 0.01) >= 2.0:
                    unique_texts.add(f"{txt} with left hand")
                    unique_texts.add(f"{txt} with right hand")
        ep_row = ep_map[eh]
        z_td = str(ep_row["task_desc_attr"]) if pd.notna(ep_row["task_desc_attr"]) else ""
        if z_td.strip():
            unique_texts.add(z_td.strip())
        if eh in ex_map:
            ex_row = ex_map[eh]
            db_td = str(ex_row["exp_task_description"]).strip()
            db_task = str(ex_row["exp_task"]).replace("_", " ").strip()
            if db_td:
                unique_texts.add(db_td)
            if db_task:
                unique_texts.add(db_task)
    for pair in DIRECTION_PROBES.values():
        unique_texts.add(pair["forward"])
        unique_texts.add(pair["reverse"])

    text_list = sorted(unique_texts)
    text_to_i = {t: i for i, t in enumerate(text_list)}
    print(f"[vlm_scorer] Encoding {len(text_list)} unique captions/prompts...", flush=True)
    txt_embs = encode_texts(model, processor, text_list, model_id=model_id, device=device, batch_size=32)

    # Cosine similarity matrix (N_frames, N_texts)
    cos_mat = img_embs @ txt_embs.T

    def cos_of(frame_row: int, text: str) -> float | None:
        t = text.strip()
        if not t or t not in text_to_i:
            return None
        return float(cos_mat[frame_row, text_to_i[t]])

    # Map (ep_hash) -> list of (frame_row, frame_idx)
    ep_frame_rows: dict[str, list[tuple[int, int]]] = {}
    for row_i, (eh, fidx) in enumerate(frame_meta):
        ep_frame_rows.setdefault(eh, []).append((row_i, fidx))

    # Build episode-level and frame-level outputs
    episodes_out: dict[str, Any] = {}
    # Pool of explorer episode primary captions for real cross-episode hard-negative wrong_object scoring
    ex_hashes_scored = [eh for eh in ex_ann["episode_hash"].tolist() if eh in ep_frame_rows]
    ep_primary_caption: dict[str, str] = {}
    for eh in ex_hashes_scored:
        # Use longest span text as primary representative span caption
        sps = ep_spans[eh]
        best_sp = max(sps, key=lambda s: s["end_idx"] - s["start_idx"])
        ep_primary_caption[eh] = best_sp["text"]

    for eh, f_rows in ep_frame_rows.items():
        ep_row = ep_map[eh]
        T = int(ep_row["T"])
        fps = int(ep_row["fps"]) if pd.notna(ep_row["fps"]) else 30
        z_td = str(ep_row["task_desc_attr"]).strip() if pd.notna(ep_row["task_desc_attr"]) else ""
        ex_row = ex_map.get(eh)
        db_td = str(ex_row["exp_task_description"]).strip() if ex_row is not None else ""
        sps = ep_spans[eh]

        per_frame: list[dict[str, Any]] = []
        zarr_sims: list[float] = []
        db_sims: list[float] = []
        zarr_attr_sims: list[float] = []
        span_sim_lists: dict[int, list[float]] = {sp["span_idx"]: [] for sp in sps}

        for row_i, fidx in f_rows:
            # Find enclosing span
            active_sp = None
            for sp in sps:
                if sp["start_idx"] <= fidx < sp["end_idx"]:
                    active_sp = sp
                    break
            if active_sp is None and sps:
                # Nearest span
                active_sp = min(sps, key=lambda s: min(abs(fidx - s["start_idx"]), abs(fidx - s["end_idx"])))
            sp_txt = active_sp["text"] if active_sp else ""
            s_zarr = cos_of(row_i, sp_txt)
            s_db = cos_of(row_i, db_td) if db_td else None
            s_attr = cos_of(row_i, z_td) if z_td else None
            s_noact = cos_of(row_i, "no action, hands resting completely still with no movement")
            s_inview = cos_of(row_i, "both hands clearly visible in the center of the camera frame")
            s_oov = cos_of(row_i, "a hand moving off-screen outside the camera view")

            if s_zarr is not None:
                zarr_sims.append(s_zarr)
                if active_sp is not None:
                    span_sim_lists[active_sp["span_idx"]].append(s_zarr)
            if s_db is not None:
                db_sims.append(s_db)
            if s_attr is not None:
                zarr_attr_sims.append(s_attr)

            per_frame.append(
                {
                    "frame_idx": fidx,
                    "time_sec": round(fidx / float(fps), 2),
                    "span_idx": active_sp["span_idx"] if active_sp else -1,
                    "zarr_sim": round(s_zarr, 4) if s_zarr is not None else None,
                    "db_sim": round(s_db, 4) if s_db is not None else None,
                    "zarr_attr_sim": round(s_attr, 4) if s_attr is not None else None,
                    "no_action_sim": round(s_noact, 4) if s_noact is not None else None,
                    "inview_sim": round(s_inview, 4) if s_inview is not None else None,
                    "oov_sim": round(s_oov, 4) if s_oov is not None else None,
                }
            )

        # Per-span mean similarity + handedness probe on unimanual spans
        span_means: dict[str, float | None] = {}
        handedness_probes: list[dict[str, Any]] = []
        for sp in sps:
            sid = sp["span_idx"]
            vals = span_sim_lists.get(sid) or []
            if not vals:
                # Score all episode frames closest to midpoint of span if none fell inside
                mid_f = (sp["start_idx"] + sp["end_idx"]) // 2
                nearest_row = min(f_rows, key=lambda rf: abs(rf[1] - mid_f))[0]
                sv = cos_of(nearest_row, sp["text"])
                span_means[str(sid)] = round(sv, 4) if sv is not None else None
            else:
                span_means[str(sid)] = round(float(np.mean(vals)), 4)

            hi = max(sp["l_tip_path_m"], sp["r_tip_path_m"])
            lo = min(sp["l_tip_path_m"], sp["r_tip_path_m"])
            if hi >= 0.25 and (hi + 0.01) / (lo + 0.01) >= 2.0:
                sp_rows = [ri for ri, fi in f_rows if sp["start_idx"] <= fi < sp["end_idx"]]
                if not sp_rows:
                    mid_f = (sp["start_idx"] + sp["end_idx"]) // 2
                    sp_rows = [min(f_rows, key=lambda rf: abs(rf[1] - mid_f))[0]]
                l_txt = f"{sp['text']} with left hand"
                r_txt = f"{sp['text']} with right hand"
                if l_txt in text_to_i and r_txt in text_to_i:
                    l_sim = float(np.mean([cos_mat[ri, text_to_i[l_txt]] for ri in sp_rows]))
                    r_sim = float(np.mean([cos_mat[ri, text_to_i[r_txt]] for ri in sp_rows]))
                    handedness_probes.append(
                        {
                            "span_idx": sid,
                            "text": sp["text"],
                            "true_dom": "right" if sp["r_tip_path_m"] >= sp["l_tip_path_m"] else "left",
                            "left_prompt_sim": round(l_sim, 4),
                            "right_prompt_sim": round(r_sim, 4),
                        }
                    )

        # Cross-episode hard-negative similarity (for real wrong_object benchmark)
        matched_cap_sim = None
        hard_neg_sims: list[dict[str, Any]] = []
        if eh in ep_primary_caption:
            my_cap = ep_primary_caption[eh]
            row_idxs = [ri for ri, _ in f_rows]
            matched_cap_sim = round(float(np.mean(cos_mat[row_idxs, text_to_i[my_cap]])), 4)
            # Compute similarity against ALL other explorer episode captions
            other_scores = []
            for oh in ex_hashes_scored:
                if oh == eh:
                    continue
                ocap = ep_primary_caption[oh]
                if ocap.lower() == my_cap.lower():
                    continue
                osim = float(np.mean(cos_mat[row_idxs, text_to_i[ocap]]))
                other_scores.append({"other_hash": oh, "other_caption": ocap, "sim": round(osim, 4)})
            # Keep top-3 hardest negatives + median negative
            other_scores.sort(key=lambda x: x["sim"], reverse=True)
            hard_neg_sims = other_scores[:5]
            med_neg = other_scores[len(other_scores) // 2] if other_scores else None
            if med_neg:
                hard_neg_sims.append({"other_hash": med_neg["other_hash"], "other_caption": med_neg["other_caption"], "sim": med_neg["sim"], "is_median": True})

        # Direction-reversal probe if applicable
        dir_probe_out = None
        if eh in DIRECTION_PROBES:
            dp = DIRECTION_PROBES[eh]
            row_idxs = [ri for ri, _ in f_rows]
            fwd_sim = float(np.mean(cos_mat[row_idxs, text_to_i[dp["forward"]]]))
            rev_sim = float(np.mean(cos_mat[row_idxs, text_to_i[dp["reverse"]]]))
            delta = fwd_sim - rev_sim
            dir_probe_out = {
                "forwardPrompt": dp["forward"],
                "reversePrompt": dp["reverse"],
                "forwardSim": round(fwd_sim, 4),
                "reverseSim": round(rev_sim, 4),
                "delta": round(delta, 4),
                "staticVlmBlind": bool(abs(delta) < 0.015 or delta <= 0.0),
            }

        # Adjacent-frame caption transition contrast (for real VLM boundary_shift benchmark)
        boundary_contrasts: list[dict[str, Any]] = []
        for i in range(len(sps) - 1):
            a1, a2 = sps[i], sps[i + 1]
            if a1["text"].lower() == a2["text"].lower():
                continue
            b = a1["end_idx"]
            # Nearest sampled frame before b vs after b
            pre = [ri for ri, fi in f_rows if a1["start_idx"] <= fi < b]
            post = [ri for ri, fi in f_rows if b <= fi < a2["end_idx"]]
            if pre and post:
                ri_pre = pre[-1]
                ri_post = post[0]
                t1, t2 = a1["text"], a2["text"]
                c_correct = (
                    float(cos_mat[ri_pre, text_to_i[t1]]) - float(cos_mat[ri_pre, text_to_i[t2]])
                    + float(cos_mat[ri_post, text_to_i[t2]]) - float(cos_mat[ri_post, text_to_i[t1]])
                ) / 2.0
                boundary_contrasts.append(
                    {
                        "span_i": a1["span_idx"],
                        "boundary_frame": b,
                        "contrast": round(c_correct, 4),
                    }
                )

        episodes_out[eh] = {
            "episode_hash": eh,
            "n_frames_scored": len(f_rows),
            "zarr_mean_sim": round(float(np.mean(zarr_sims)), 4) if zarr_sims else None,
            "db_mean_sim": round(float(np.mean(db_sims)), 4) if db_sims else None,
            "zarr_attr_mean_sim": round(float(np.mean(zarr_attr_sims)), 4) if zarr_attr_sims else None,
            "margin_db_minus_zarr": (
                round(float(np.mean(db_sims) - np.mean(zarr_sims)), 4)
                if (db_sims and zarr_sims)
                else None
            ),
            "matched_primary_sim": matched_cap_sim,
            "hard_negatives": hard_neg_sims,
            "direction_probe": dir_probe_out,
            "handedness_probes": handedness_probes,
            "boundary_contrasts": boundary_contrasts,
            "span_mean_sims": span_means,
            "frames": per_frame,
        }

    elapsed = round(time.time() - t0, 1)
    result = {
        "model_id": model_id,
        "device": device,
        "logit_scale": round(logit_scale, 4),
        "logit_bias": round(logit_bias, 4),
        "episodes_scored": len(episodes_out),
        "frames_scored": len(all_images),
        "elapsed_sec": elapsed,
        "episodes": episodes_out,
    }
    with open(cache_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    print(
        f"[vlm_scorer] Saved {cache_path} ({len(episodes_out)} eps, {len(all_images)} frames) in {elapsed}s",
        flush=True,
    )
    return result


if __name__ == "__main__":
    force_flag = "--force" in sys.argv
    run_vlm_scoring(force=force_flag)
