"""Fast PyAV frame extractor for VLM scoring (~6s for all 43 Mecka MP4s).

Saves 320x180 RGB JPEGs into `pipeline/cache/vlm_frames/<hash>_f<idx>.jpg` so
`vlm_scorer.py` (PyTorch/SigLIP env) loads them directly with PIL in <0.3s
without slow Windows MSMF seeking.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import av
import numpy as np
import pandas as pd

from .paths import CACHE_DIR, MULTIMODAL_DATA_DIR, ensure_output_dirs, find_mp4

# Keep in exact sync with vlm_scorer.FEATURED_EXTRA_FRAMES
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


def extract_all_vlm_frames() -> dict[str, list[int]]:
    t0 = time.time()
    ensure_output_dirs()
    out_dir = CACHE_DIR / "vlm_frames"
    out_dir.mkdir(parents=True, exist_ok=True)

    ep_df = pd.read_csv(MULTIMODAL_DATA_DIR / "episodes_annotation_summary.csv")
    ex_df = pd.read_csv(MULTIMODAL_DATA_DIR / "explorer_overlap.csv")
    ep_map = {r["episode_hash"]: r for _, r in ep_df.iterrows()}
    ex_ann = ex_df[ex_df["ann_n"] > 0]

    target_hashes = list(ex_ann["episode_hash"].tolist())
    for fh in FEATURED_EXTRA_FRAMES:
        if fh not in target_hashes and find_mp4(fh) is not None:
            target_hashes.append(fh)

    import cv2

    manifest: dict[str, list[int]] = {}
    total_saved = 0
    for eh in target_hashes:
        mp4 = find_mp4(eh)
        if mp4 is None:
            continue
        T = int(ep_map[eh]["T"])
        is_feat = eh in FEATURED_EXTRA_FRAMES
        n_grid = 14 if is_feat else 10
        grid_f = np.linspace(min(30, max(0, T - 1)), max(0, T - 15), n_grid).round().astype(int).tolist()
        req = sorted(set(grid_f + [min(max(0, f), T - 1) for f in FEATURED_EXTRA_FRAMES.get(eh, [])]))
        wanted = set(req)
        max_f = max(wanted)

        saved_here: list[int] = []
        # Check if all already cached
        missing = {f for f in wanted if not (out_dir / f"{eh}_f{f}.jpg").is_file()}
        if missing:
            container = av.open(str(mp4))
            for i, frame in enumerate(container.decode(video=0)):
                if i in missing:
                    bgr = frame.to_ndarray(format="bgr24")
                    cv2.imwrite(str(out_dir / f"{eh}_f{i}.jpg"), bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
                if i >= max_f:
                    break
            container.close()

        for f in req:
            if (out_dir / f"{eh}_f{f}.jpg").is_file():
                saved_here.append(int(f))
                total_saved += 1
        manifest[eh] = saved_here

    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[extract_vlm_frames] Extracted {total_saved} frames across {len(manifest)} MP4s in {time.time() - t0:.1f}s", flush=True)
    return manifest


if __name__ == "__main__":
    extract_all_vlm_frames()
