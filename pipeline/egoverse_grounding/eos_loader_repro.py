"""Live reproduction & verification of the EgoVerse ZarrActionExpertDataset EOS bug.

Mirrors the exact indexing logic in `GaTech-RL2/EgoVerse` commit `9a4194b`:
  `egomimic/rldb/zarr/zarr_dataset_action_expert.py` lines 64-73 and 144-162.

Compares unpatched (inclusive `range(start_idx, end_idx + 1)` and `eos = end_idx`)
against patched (half-open `range(start_idx, min(end_idx, T))` and
`eos = min(end_idx - 1, T - 1)`) directly on real local Mecka Zarr v3 stores.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import zarr


def _decode_anns(store: zarr.Group) -> list[dict[str, Any]]:
    if "annotations" not in store.array_keys():
        return []
    out = []
    for raw in store["annotations"][:]:
        while isinstance(raw, np.ndarray):
            raw = raw.item() if raw.shape == () else raw.flat[0]
        if isinstance(raw, (bytes, bytearray, np.bytes_)):
            rec = json.loads(bytes(raw).decode("utf-8"))
        else:
            rec = json.loads(raw)
        if isinstance(rec, dict):
            out.append(rec)
    return out


def annotation_text_for_frame(anns: list[dict[str, Any]], frame_idx: int) -> str:
    """Exact replica of ZarrDataset._annotation_text_for_frame: start_idx <= t < end_idx."""
    for ann in anns:
        if int(ann["start_idx"]) <= frame_idx < int(ann["end_idx"]):
            return str(ann["text"]).strip()
    return ""


def build_annotation_map_unpatched(anns: list[dict[str, Any]]) -> dict[int, int]:
    """Buggy upstream _load_annotation_map: inclusive range(start_idx, end_idx + 1)."""
    amap: dict[int, int] = {}
    for i, ann in enumerate(anns):
        s, e = int(ann.get("start_idx", -1)), int(ann.get("end_idx", -1))
        for idx in range(s, e + 1):
            amap[idx] = i
    return amap


def build_annotation_map_patched(anns: list[dict[str, Any]], total_frames: int) -> dict[int, int]:
    """Patched _load_annotation_map: half-open range(max(0, start_idx), min(end_idx, T))."""
    amap: dict[int, int] = {}
    for i, ann in enumerate(anns):
        s = max(0, int(ann.get("start_idx", -1)))
        e = min(int(ann.get("end_idx", -1)), total_frames)
        if e <= s:
            continue
        for idx in range(s, e):
            amap[idx] = i
    return amap


def probe_zarr_eos(zarr_path: str | Path) -> dict[str, Any]:
    """Run BOTH unpatched and patched EOS reads directly against a real Zarr v3 store."""
    store = zarr.open_group(str(zarr_path), mode="r")
    T = int(store.attrs["total_frames"])
    head_arr = store["obs_head_pose"]
    arr_len = int(head_arr.shape[0])
    anns = _decode_anns(store)

    if not anns:
        return {
            "status": "no_annotations",
            "total_frames": T,
            "array_length": arr_len,
            "span_count": 0,
            "terminal_span_idx": -1,
            "exclusive_end_idx": 0,
            "unpatched_read_idx": 0,
            "patched_read_idx": 0,
            "unpatched_result": "No annotations in store",
            "patched_result": "No annotations in store",
            "frames_recovered": 0,
            "interior_leak_example": None,
        }

    term_idx = len(anns) - 1
    term = anns[term_idx]
    s_term = int(term["start_idx"])
    e_term = int(term["end_idx"])

    # Unpatched read at eos = e_term
    unpatched_idx = e_term
    unpatched_error: str | None = None
    unpatched_all_zero = False
    try:
        # Mirrors EpisodeReader.read({key: (frame_idx, None)}) -> arr[frame_idx:frame_idx+1][0]
        row_u = np.asarray(head_arr[unpatched_idx : unpatched_idx + 1][0], dtype=np.float64)
        kp_u = np.asarray(
            store["left.obs_keypoints"][unpatched_idx : unpatched_idx + 1][0], dtype=np.float64
        )
        unpatched_all_zero = bool(np.all(row_u == 0.0) and np.all(kp_u == 0.0))
        if unpatched_all_zero:
            unpatched_result = (
                f"SILENT CORRUPTION: read padded frame {unpatched_idx} (T={T}, shape={arr_len}) -> "
                f"obs_head_pose={np.round(row_u, 3).tolist()} & left.obs_keypoints all-zero"
            )
        else:
            unpatched_result = (
                f"Read frame {unpatched_idx} (quat_norm={float(np.linalg.norm(row_u[3:7])):.4f}); "
                f"text='{annotation_text_for_frame(anns, unpatched_idx)}'"
            )
    except Exception as exc:
        unpatched_error = f"{type(exc).__name__}: {exc}"
        unpatched_result = (
            f"{unpatched_error} on frame {unpatched_idx} (T={T}, shape={arr_len}) -> "
            f"caught by __getitem__, silently resamples & drops all {min(e_term, T) - max(0, s_term)} frames of terminal span"
        )

    # Patched read at eos = min(e_term - 1, T - 1)
    patched_idx = max(max(0, s_term), min(e_term - 1, T - 1))
    row_p = np.asarray(head_arr[patched_idx : patched_idx + 1][0], dtype=np.float64)
    kp_p = np.asarray(
        store["left.obs_keypoints"][patched_idx : patched_idx + 1][0], dtype=np.float64
    )
    patched_text = annotation_text_for_frame(anns, patched_idx)
    patched_nonzero = bool(not np.all(row_p == 0.0) and not np.all(kp_p == 0.0))
    patched_result = (
        f"VALID EOS frame {patched_idx}: quat_norm={float(np.linalg.norm(row_p[3:7])):.4f}, "
        f"nonzero_kp={patched_nonzero}, eos_text='{patched_text[:60]}'"
    )

    # Classify bug status
    if unpatched_error is not None:
        status = "index_error_drop"
        frames_recovered = max(0, min(e_term, T) - max(0, s_term))
    elif unpatched_all_zero and e_term >= T:
        status = "zero_padded_eos"
        frames_recovered = max(0, min(e_term, T) - max(0, s_term))
    elif e_term > T:
        status = "oob_legacy"
        frames_recovered = max(0, min(e_term, T) - max(0, s_term))
    else:
        status = "ok"
        frames_recovered = 0

    # Check interior transition EOS caption leak (first contiguous transition with distinct text)
    interior_leak = None
    for i in range(len(anns) - 1):
        a1, a2 = anns[i], anns[i + 1]
        if int(a1["end_idx"]) == int(a2["start_idx"]):
            b = int(a1["end_idx"])
            t1 = str(a1["text"]).strip()
            t2 = str(a2["text"]).strip()
            unp_eos_txt = annotation_text_for_frame(anns, b)
            pat_eos_txt = annotation_text_for_frame(anns, max(int(a1["start_idx"]), b - 1))
            if t1 != t2:
                interior_leak = {
                    "boundaryFrame": b,
                    "spanText": t1,
                    "unpatchedEosText": unp_eos_txt,
                    "patchedEosText": pat_eos_txt,
                }
                break
    # Fallback to any contiguous transition if all had identical text
    if interior_leak is None:
        for i in range(len(anns) - 1):
            a1, a2 = anns[i], anns[i + 1]
            if int(a1["end_idx"]) == int(a2["start_idx"]):
                b = int(a1["end_idx"])
                interior_leak = {
                    "boundaryFrame": b,
                    "spanText": str(a1["text"]).strip(),
                    "unpatchedEosText": annotation_text_for_frame(anns, b),
                    "patchedEosText": annotation_text_for_frame(
                        anns, max(int(a1["start_idx"]), b - 1)
                    ),
                }
                break

    return {
        "status": status,
        "total_frames": T,
        "array_length": arr_len,
        "span_count": len(anns),
        "terminal_span_idx": term_idx,
        "exclusive_end_idx": e_term,
        "unpatched_read_idx": unpatched_idx,
        "patched_read_idx": patched_idx,
        "unpatched_result": unpatched_result,
        "patched_result": patched_result,
        "frames_recovered": frames_recovered,
        "interior_leak_example": interior_leak,
        "patched_quat_norm": float(np.linalg.norm(row_p[3:7])),
        "unpatched_all_zero": unpatched_all_zero,
        "unpatched_error": unpatched_error,
    }
