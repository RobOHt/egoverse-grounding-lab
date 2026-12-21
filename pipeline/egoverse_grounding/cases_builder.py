"""Build the 16 featured deep-dive CaseEpisode records, render crisp 480x270
skeleton-overlaid JPEG frames, and build all 493 EpisodeRow records.

Runs under the Zarr/PyAV/OpenCV Python 3.13 environment.
ZERO operator IDs or PII are ever written.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import av
import cv2
import numpy as np
import pandas as pd

from .boundary_snapper import evaluate_boundary, snap_episode_boundaries
from .eos_loader_repro import probe_zarr_eos
from .kinematics import (
    FINGER_EDGES,
    IMG_H,
    IMG_W,
    load_zarr_episode,
    span_tips_path_length,
)
from .laterality import classify_laterality, enrich_caption_with_laterality
from .paths import FRAMES_OUT_DIR, find_mp4, find_zarr
from .verifier_benchmark import ADJUDICATION_SPECS

# BGR colors for crisp subtle skeleton overlay (Cyan=Left, Orange=Right)
COL_L = (240, 210, 40)
COL_R = (35, 135, 255)
RE_EXACT_NON_ACTION = re.compile(r"^\s*(?:no\s+action|idle)\s*$", re.I)

# All 16 featured deep-dive cases (15 MP4-backed + 1 mono padded EOS case)
FEATURED_CASE_SPECS: list[dict[str, Any]] = [
    {
        "hash": "69b92dedfe5dea81e8054629",
        "title": "Mid-Swing Peak-Velocity Cuts & Left-Hand OOV",
        "primaryDefectTag": "peak_velocity_cut",
        "failureClass": "temporal_boundary",
        "summary": "Span 7->8 boundary cuts at f=1680 (56.0s) right at L=1.11 m/s peak ballistic reach (97.8th pct) and f=1952 cuts at R=1.17 m/s. DP boundary snapping shifts cuts to post-contact dwell troughs; Span 1 also exhibits 22.5% left-hand OOV.",
        "visualGroundTruthVerdict": "MP4 confirms hands are mid-flight toward sink at f=1680 and f=1952 before decelerating at contact ~0.5s later; DB ('dishwashing') and Zarr spans semantically agree.",
        "adjudicationGroundTruth": "both_ok",
        "framesSpec": [
            (350, "Span 1: Left hand OOV (0/21 joints)", "defect"),
            (1650, "Span 7->8: Pre-cut motion trough", "boundary_after"),
            (1680, "Span 7->8: Exact un-snapped peak cut (1.02 m/s)", "boundary_before"),
            (1695, "Span 7->8: Post-contact deceleration (+0.5s)", "context"),
            (1952, "Span 10->11: Exact un-snapped peak cut (0.99 m/s)", "boundary_before"),
        ],
    },
    {
        "hash": "696ac826ba086f973109c984",
        "title": "Active 'NO ACTION' + DB Direction Reversal + EOS Drop",
        "primaryDefectTag": "false_no_action",
        "failureClass": "visible_omission",
        "summary": "Triple-failure case: (1) Span 4 labeled 'NO ACTION' (5.07s) has 1.99 m right-tip motion & 0% strict idle; (2) Explorer DB reverses transfer direction (bags->container vs actual container->bags); (3) unpadded end_idx=3283 raises IndexError in ZarrActionExpertDataset, dropping 943 terminal frames.",
        "visualGroundTruthVerdict": "MP4 confirms scooping white powder FROM container INTO bags (Zarr right, DB reversed) AND vigorous bag placement + clapping powder off hands during 'NO ACTION'.",
        "adjudicationGroundTruth": "zarr_right",
        "framesSpec": [
            (300, "Span 0: Scooping powder container -> bag", "context"),
            (1800, "Span 4 start ('NO ACTION'): Active bag placement", "defect"),
            (1876, "Span 4 mid ('NO ACTION'): Clapping powder off hands", "defect"),
            (1945, "Span 4 end ('NO ACTION'): Hands still moving", "defect"),
            (2045, "Span 5: Reposition containers (L hand near edge)", "eos_bug"),
        ],
    },
    {
        "hash": "6972c57bf759c9e8c92a617d",
        "title": "Active Cup Stacking Mislabeled 'no action'",
        "primaryDefectTag": "false_no_action",
        "failureClass": "visible_omission",
        "summary": "Terminal Span 15 (f=2433..2482, 1.63s) is labeled 'no action' despite 0.52 m right fingertip path, 0.65 m/s p90 speed (0.73 m/s peak), 39.6 cm workspace sweep, and 0% strict idle — plus unpadded end_idx=2482 triggers EOS IndexError.",
        "visualGroundTruthVerdict": "MP4 confirms demonstrator actively places and aligns a sealed snack cup onto the retail display stack throughout Span 15.",
        "adjudicationGroundTruth": "both_ok",
        "framesSpec": [
            (600, "Span 4: Sealing snack cup with lid", "context"),
            (2420, "Span 14 end: Approaching cup stack", "boundary_before"),
            (2450, "Span 15 mid ('no action'): Active stacking", "defect"),
            (2475, "Span 15 end ('no action'): Peak 0.73 m/s motion", "defect"),
        ],
    },
    {
        "hash": "69716a85a3492b577d5cab5a",
        "title": "Ghost Off-Screen Right Hand (76.3% & 52.0% OOV)",
        "primaryDefectTag": "ghost_oov_hand",
        "failureClass": "visible_omission",
        "summary": "Spans 10-11 ('place screwdriver on table' & 'place plug in cardboard box, pick up plug from tray') project the right hand 76.3% and 52.0% completely off-screen (0/21 joints) while Zarr writes a 1.38 m/s phantom skeleton and text omits that the left hand executes the task.",
        "visualGroundTruthVerdict": "MP4 confirms right hand is completely outside the right frame border while left hand visibly places plugs; Zarr right-hand 3D pose is an extrapolated ghost.",
        "adjudicationGroundTruth": "not_applicable",
        "framesSpec": [
            (1450, "Span 10 start: Right hand exiting view", "context"),
            (1500, "Span 10: Right hand 0/21 joints in frame (OOV)", "defect"),
            (1550, "Span 10: Sustained off-camera ghost skeleton", "defect"),
            (1635, "Span 11: Left hand active while R ghost hits 1.38 m/s", "defect"),
            (1665, "Span 11: Right hand re-entering lower edge", "context"),
        ],
    },
    {
        "hash": "696d980fd1d395fa4960af68",
        "title": "Border-Distorted Ghost Hand Skeleton (35.8% OOV)",
        "primaryDefectTag": "ghost_oov_hand",
        "failureClass": "visible_omission",
        "summary": "Span 2 (f=459..540, 2.7s, 'hold screwdriver, place metal bracket on table') has right hand projecting 35.8% fully out of the 640x360 camera image with a distorted border skeleton surging to 0.97 m/s.",
        "visualGroundTruthVerdict": "MP4 shows right hand clipped past the frame margin while projected skeleton stretches off-screen.",
        "adjudicationGroundTruth": "not_applicable",
        "framesSpec": [
            (462, "Span 2 start: Screwdriver in view", "context"),
            (485, "Span 2: Right hand projecting outside border", "defect"),
            (510, "Span 2: Distorted off-frame right skeleton", "defect"),
            (535, "Span 2 end: 0.97 m/s edge skeleton surge", "defect"),
        ],
    },
    {
        "hash": "69b5685bc4d1de4eaf0d3035",
        "title": "Zarr Hallucination: Cookie Fondant Labeled 'Clay & Scalpel'",
        "primaryDefectTag": "zarr_hallucination",
        "failureClass": "silent_substitution",
        "summary": "0% token overlap between Explorer DB ('decorating_cookies': pink fondant on yellow circular cookie base) and all 4 Zarr spans ('carve clay with scalpel'). Classic silent substitution: fluent, schema-valid Zarr captions name the wrong material and tool.",
        "visualGroundTruthVerdict": "MP4 unambiguously shows rolling pin, cookie cutters, stacked round frosted cookie bases, and craft knife trimming pink fondant. Explorer DB and Zarr attr are RIGHT; Zarr annotations are WRONG.",
        "adjudicationGroundTruth": "db_right",
        "framesSpec": [
            (200, "Span 0: Pink fondant & cookie cutters visible", "defect"),
            (900, "Span 1: Trimming pink fondant on yellow cookie base", "defect"),
            (1600, "Span 2: Removing excess pink fondant trim", "defect"),
            (2400, "Span 3: Detailing fondant design with craft knife", "defect"),
        ],
    },
    {
        "hash": "69b1c3d03780875f4907ba3c",
        "title": "Zarr Tool Hallucination + 40.6s Monolithic Span Collapse",
        "primaryDefectTag": "zarr_hallucination",
        "failureClass": "silent_substitution",
        "summary": "Collapses an entire 40.63s active current episode into 1 monolithic span ('clean chain with tweezers', 0% overlap with DB) AND terminates at end_idx=1219 == T, so unpatched ZarrActionExpertDataset drops 100% of frames!",
        "visualGroundTruthVerdict": "MP4 confirms metal pliers repairing links/pins of a watch band on a workbench (even a sleeping white cat at top-left, accurately listed in DB objects). Explorer DB is RIGHT; Zarr is WRONG on tool, verb, and granularity.",
        "adjudicationGroundTruth": "db_right",
        "framesSpec": [
            (150, "5.0s: Metal pliers gripping watch band links", "defect"),
            (450, "15.0s: Adjusting bracelet pin with pliers (+ cat top-left)", "defect"),
            (750, "25.0s: Continued watch-band link repair", "defect"),
            (1050, "35.0s: Single 40.6s span fails EOS read at f=1219", "eos_bug"),
        ],
    },
    {
        "hash": "696e88c5f30588a493c07e62",
        "title": "Explorer DB Hallucination: Foam Letters Called 'Drawing M-E-M-B-E-R'",
        "primaryDefectTag": "db_hallucination",
        "failureClass": "silent_substitution",
        "summary": "Live Explorer DB surfaces task='drawing', objects=['pen'], and description claiming a black pen traces 'M','E','M','B','E','R' onto styrofoam — completely contradicted by 8 Zarr spans ('remove scrap from foam letter') and video.",
        "visualGroundTruthVerdict": "MP4 proves demonstrator peels excess foam scrap off pre-cut 3D white styrofoam letters/numbers; zero pen and zero tracing occur. Zarr spans & Zarr attr are RIGHT; Explorer DB VLM hallucinated.",
        "adjudicationGroundTruth": "zarr_right",
        "framesSpec": [
            (200, "Span 0: Holding pre-cut white foam cutout (no pen)", "defect"),
            (1000, "Span 3: Removing foam scrap from 3D foam number", "defect"),
            (1800, "Span 5: Cleaning scrap off foam letter", "context"),
            (2600, "Span 7: Stacking finished foam letters on table", "context"),
        ],
    },
    {
        "hash": "696baeb879188f9419302990",
        "title": "Explorer DB Hallucination: Retail Snacks Called 'Incense Cones'",
        "primaryDefectTag": "db_hallucination",
        "failureClass": "silent_substitution",
        "summary": "Explorer DB labels this Indonesian retail snack stall 'packaging_incense' with 'incense_cones', whereas all 6 Zarr spans describe filling clear plastic cups with snacks and sealing lids.",
        "visualGroundTruthVerdict": "MP4 shows retail snack stall signage ('MELAYANI PEMBELIAN GROSIR DAN ECER') and tan crispy snack sticks packed into clear food cups. Zarr is RIGHT; Explorer DB hallucinated incense cones.",
        "adjudicationGroundTruth": "zarr_right",
        "framesSpec": [
            (150, "Span 0: Packing crispy snack sticks into clear cup", "defect"),
            (700, "Span 1: Sealing food cup lid at retail stall", "context"),
            (1400, "Span 4: Scooping snack pieces from bulk bin", "defect"),
            (2000, "Span 5: Sealing lid (end_idx=2206 -> EOS IndexError)", "eos_bug"),
        ],
    },
    {
        "hash": "69b4a042e7e57ee3fa956c77",
        "title": "Source<->Destination Direction Reversal & Static VLM Blindness",
        "primaryDefectTag": "direction_reversal",
        "failureClass": "silent_substitution",
        "summary": "Explorer DB claims sorting beads 'from a patterned mat into a plastic container', while Zarr spans state 'move beads from container to table'. Real SigLIP scores forward and reversed prompts almost identically — exposing static image-text direction blindness.",
        "visualGroundTruthVerdict": "MP4 confirms beads are picked OUT of the plastic container and placed onto sorted piles on the patterned mat. Zarr & Zarr attr are RIGHT; Explorer DB reversed direction.",
        "adjudicationGroundTruth": "zarr_right",
        "framesSpec": [
            (200, "6.7s: Picking bead from plastic container", "defect"),
            (700, "23.3s: Placing bead onto patterned mat template", "defect"),
            (1300, "43.3s: Container -> mat transfer continues", "context"),
            (2000, "66.7s: Static frames look identical under reversal", "context"),
        ],
    },
    {
        "hash": "69ba00995ce896083ab0d6fe",
        "title": "Hallucinated Paper-Cut Step + Placeholder Constant Head Pose",
        "primaryDefectTag": "db_hallucination",
        "failureClass": "silent_substitution",
        "summary": "Explorer DB hallucinates 'then testing the sharpness on a piece of paper' from a background sheet that stays untouched for all 92s; Zarr also pairs both spans with a frozen constant placeholder obs_head_pose.",
        "visualGroundTruthVerdict": "MP4 confirms knife is sharpened repeatedly while the white paper on the left sits untouched through f=2745 (91.5s / 92.0s). Zarr spans are right to omit the paper test.",
        "adjudicationGroundTruth": "zarr_right",
        "framesSpec": [
            (600, "Span 0 (20s): Sharpening knife; paper untouched at left", "context"),
            (1500, "Span 1 (50s): Same-text split; paper still untouched", "defect"),
            (2400, "Span 1 (80s): Still sharpening; constant head pose", "defect"),
            (2745, "Span 1 end (91.5s): Clip ends with paper untouched", "defect"),
        ],
    },
    {
        "hash": "69b4b403d99f32c1d5332249",
        "title": "Three-Way Caption Divergence: Zarr Attr Hallucinates Wooden Sticks",
        "primaryDefectTag": "db_hallucination",
        "failureClass": "silent_substitution",
        "summary": "Proves Mecka Zarrs carry THREE independent text sources: Explorer DB ('cutting_paper') and Zarr spans ('cut red card with scissors') agree with the video, while zarr.attrs['task_description'] hallucinates 'attaching a red decorative card to a bundle of wooden sticks'.",
        "visualGroundTruthVerdict": "MP4 confirms trimming a red decorative card with scissors (DB & Zarr spans BOTH RIGHT; zarr.attrs['task_description'] hallucinated wooden sticks). Episode also has constant placeholder head pose.",
        "adjudicationGroundTruth": "both_ok",
        "framesSpec": [
            (300, "10.0s: Cutting red decorative card with scissors", "context"),
            (900, "30.0s: Trimming red card (no wooden sticks attached)", "defect"),
            (1500, "50.0s: Second identical span ('cut red card')", "context"),
            (2100, "70.0s: Continued scissor trimming", "context"),
        ],
    },
    {
        "hash": "69b5336c9e5d189b4aae8437",
        "title": "1.10 m SLAM Teleport Inside Annotated Span (18 Frames Before EOS)",
        "primaryDefectTag": "slam_jump_in_span",
        "failureClass": "loader_corruption",
        "summary": "The sole active current-generation episode with a >10 cm SLAM head jump inside an annotated span: at f=655 inside Span 2 ('adjust snack packets on table, place red snack packet on stack'), obs_head_pose teleports +1.10 m and wrists jump +1.03 m just 18 frames before span EOS.",
        "visualGroundTruthVerdict": "MP4 shows continuous normal table motion at f=640..670 while SLAM relocalization snaps the world pose +1.10 m at f=655, corrupting head-relative action chunks.",
        "adjudicationGroundTruth": "not_applicable",
        "framesSpec": [
            (350, "Span 2: Normal snack-packet manipulation", "context"),
            (640, "f=640 (-0.5s pre-jump): Clean SLAM pose", "context"),
            (655, "f=655: +1.10 m SLAM head & wrist teleport!", "defect"),
            (670, "f=670: 3 frames before Span 2 EOS", "eos_bug"),
        ],
    },
    {
        "hash": "696be4428318b8ceb8224a93",
        "title": "Micro-Motion Caveat: 95.3% Strict Idle Is Real PCB Probing",
        "primaryDefectTag": "micro_motion_caveat",
        "failureClass": "caveat",
        "summary": "Highest strict-idle current episode in the 493-episode corpus (95.3% & 91.0% strict idle, 5.4 cm max wrist bbox across 51.5s) — visually proves kinematics-only idle flags MUST receive visual/VLM triage rather than blind auto-dropping.",
        "visualGroundTruthVerdict": "MP4 proves genuine precision electronics bench work: holding two multimeter probes steady on a green PCB at 0.00-0.04 m/s (valid action, though arbitrarily split into 2 identical spans at f=1546).",
        "adjudicationGroundTruth": "not_applicable",
        "framesSpec": [
            (100, "Span 0 (3.3s): Steady multimeter probing on PCB", "context"),
            (1100, "Span 0 (36.7s): 95.3% strict idle = fine probe hold", "context"),
            (1546, "f=1546: Arbitrary same-text span split", "boundary_before"),
            (2150, "Span 1 (71.7s): Continued steady bench probing", "context"),
        ],
    },
    {
        "hash": "696b4ac628ab12fee3734eb3",
        "title": "0.63 s Clip-End Truncated Multi-Action Caption",
        "primaryDefectTag": "truncated_span",
        "failureClass": "temporal_boundary",
        "summary": "Terminal Span 12 crams a 2-clause action ('pick up screwdriver, hold screwdriver on plug') into just 19 frames (0.633 s, f=2664..2683) at clip end — cutting off mid-lift before the screwdriver ever reaches the plug (and triggering EOS IndexError at f=2683).",
        "visualGroundTruthVerdict": "MP4 confirms video hard-cuts at f=2682 while the hand is still raising the screwdriver off the table; 'hold screwdriver on plug' never happens.",
        "adjudicationGroundTruth": "not_applicable",
        "framesSpec": [
            (2400, "Span 11 context: Prior assembly step", "context"),
            (2650, "f=2650: Previous span ending before lift", "boundary_before"),
            (2664, "f=2664: Span 12 start (0.63s window)", "defect"),
            (2673, "f=2673: Mid-lift off table (plug untouched)", "defect"),
            (2682, "f=2682: Clip hard-cuts before screwdriver reaches plug", "eos_bug"),
        ],
    },
    {
        "hash": "6a118f8400bd52fce52cb904",
        "title": "Silent All-Zero EOS Goal Corruption on Padded Mono Episode",
        "primaryDefectTag": "eos_zero_padding",
        "failureClass": "loader_corruption",
        "summary": "Representative of 135/144 padded mono episodes (T=3599, zarr array shape=3600): unpatched ZarrActionExpertDataset indexes eos=3599 WITHOUT raising IndexError and silently feeds obs_head_pose=[0,0,0,0,0,0,0] and all-zero keypoints as the EOS goal observation! Also duplicates task_description across 120s (violating §8.1).",
        "visualGroundTruthVerdict": "No preview MP4 exists in R2 for mono episodes; verified live directly against the Zarr v3 store arrays (frame 3599 all-zero vs patched frame 3598 valid unit quaternion).",
        "adjudicationGroundTruth": "not_applicable",
        "framesSpec": [],
    },
]


def _decode_frames_pyav(mp4_path: Path, frame_indices: list[int]) -> dict[int, np.ndarray]:
    wanted = set(int(f) for f in frame_indices)
    if not wanted:
        return {}
    max_f = max(wanted)
    out: dict[int, np.ndarray] = {}
    container = av.open(str(mp4_path))
    for i, frame in enumerate(container.decode(video=0)):
        if i in wanted:
            out[i] = frame.to_ndarray(format="bgr24")
        if i >= max_f and len(out) == len(wanted):
            break
    container.close()
    return out


def _draw_subtle_skeleton(
    img: np.ndarray,
    u: np.ndarray,
    v: np.ndarray,
    z: np.ndarray,
    sx: float,
    sy: float,
    color: tuple[int, int, int],
) -> None:
    """Draw clean, crisp 2D projected hand skeleton without any baked text banners."""
    overlay = img.copy()
    for a, b in FINGER_EDGES:
        if z[a] > 0.01 and z[b] > 0.01:
            p1 = (int(round(u[a] * sx)), int(round(v[a] * sy)))
            p2 = (int(round(u[b] * sx)), int(round(v[b] * sy)))
            if max(abs(p1[0]), abs(p1[1]), abs(p2[0]), abs(p2[1])) < 4000:
                cv2.line(overlay, p1, p2, color, 2, cv2.LINE_AA)
    for j in range(21):
        if z[j] > 0.01:
            p = (int(round(u[j] * sx)), int(round(v[j] * sy)))
            if max(abs(p[0]), abs(p[1])) < 4000:
                cv2.circle(overlay, p, 3, color, -1, cv2.LINE_AA)
    cv2.addWeighted(overlay, 0.85, img, 0.15, 0.0, img)


def render_clean_frame(
    bgr: np.ndarray,
    kin: dict[str, Any],
    fidx: int,
    out_path: Path,
    target_w: int = 480,
    target_h: int = 270,
    jpeg_quality: int = 82,
) -> None:
    """Resize to 480x270, overlay subtle Cyan/Orange 2D hand skeletons, save compact JPEG."""
    img = cv2.resize(bgr, (target_w, target_h), interpolation=cv2.INTER_AREA)
    sx = target_w / float(IMG_W)
    sy = target_h / float(IMG_H)
    if kin["ul"] is not None:
        _draw_subtle_skeleton(img, kin["ul"][fidx], kin["vimg_l"][fidx], kin["zl"][fidx], sx, sy, COL_L)
        _draw_subtle_skeleton(img, kin["ur"][fidx], kin["vimg_r"][fidx], kin["zr"][fidx], sx, sy, COL_R)
    cv2.imwrite(str(out_path), img, [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_quality])


def build_featured_cases(
    ep_df: pd.DataFrame,
    sp_df: pd.DataFrame,
    ex_df: pd.DataFrame,
    vlm_cache: dict[str, Any],
) -> list[dict[str, Any]]:
    """Build all 16 featured CaseEpisode records and render all crisp 480x270 JPEG frames."""
    ep_map = {r["episode_hash"]: r for _, r in ep_df.iterrows()}
    ex_map = {r["episode_hash"]: r for _, r in ex_df.iterrows()}
    vlm_eps = vlm_cache.get("episodes", {})
    model_id = str(vlm_cache.get("model_id", "google/siglip-base-patch16-224"))

    ex_margins = [
        float(vlm_eps[eh]["margin_db_minus_zarr"])
        for eh in ex_map
        if eh in vlm_eps and vlm_eps[eh].get("margin_db_minus_zarr") is not None
    ]
    length_bias = float(np.median(ex_margins)) if ex_margins else 0.035

    cases_out: list[dict[str, Any]] = []
    rendered_files: set[str] = set()

    for spec in FEATURED_CASE_SPECS:
        eh = spec["hash"]
        ep_r = ep_map[eh]
        ex_r = ex_map.get(eh)
        zp = find_zarr(eh)
        mp4 = find_mp4(eh)
        kin = load_zarr_episode(zp)
        T = kin["T"]
        fps = kin["fps"]
        anns = kin["annotations"]

        # Snap boundaries at default W=1.0s
        snapped_anns, brecs = snap_episode_boundaries(
            kin["vmax"], anns, fps=fps, window_sec=1.0, min_span_frames=15
        )
        brec_by_si = {br["span_i"]: br for br in brecs}

        # Live EOS probe directly against Zarr store
        eos_raw = probe_zarr_eos(zp)
        eos_status = eos_raw["status"]
        if eos_status not in ("index_error_drop", "zero_padded_eos", "ok"):
            eos_status = "index_error_drop"
        eos_probe = {
            "status": eos_status,
            "terminalSpanIdx": int(eos_raw["terminal_span_idx"]),
            "exclusiveEndIdx": int(eos_raw["exclusive_end_idx"]),
            "unpatchedReadIdx": int(eos_raw["unpatched_read_idx"]),
            "patchedReadIdx": int(eos_raw["patched_read_idx"]),
            "unpatchedResult": str(eos_raw["unpatched_result"]),
            "patchedResult": str(eos_raw["patched_result"]),
            "interiorLeakExample": eos_raw["interior_leak_example"],
        }

        # Downsample synchronized kinematic curves to 2 Hz (every 15 frames)
        step_2hz = max(1, fps // 2)
        idx_2hz = list(range(0, T, step_2hz))
        if idx_2hz[-1] != T - 1:
            idx_2hz.append(T - 1)
        timeline_sec = [round(i / float(fps), 2) for i in idx_2hz]
        left_curve = [round(float(kin["vl"][i]), 3) for i in idx_2hz]
        right_curve = [round(float(kin["vr"][i]), 3) for i in idx_2hz]
        max_curve = [round(float(kin["vmax"][i]), 3) for i in idx_2hz]
        oov_curve = [int(kin["oov_l"][i]) + int(kin["oov_r"][i]) for i in idx_2hz]

        # Real SigLIP scores for this episode
        ve = vlm_eps.get(eh)
        vlm_times: list[float] = []
        vlm_zarr_curve: list[float] = []
        vlm_db_curve: list[float] = []
        vlm_frame_lookup: dict[int, dict[str, Any]] = {}
        if ve is not None:
            for fr in sorted(ve["frames"], key=lambda x: x["frame_idx"]):
                vlm_frame_lookup[int(fr["frame_idx"])] = fr
                vlm_times.append(float(fr["time_sec"]))
                vlm_zarr_curve.append(float(fr["zarr_sim"]) if fr.get("zarr_sim") is not None else 0.0)
                if fr.get("db_sim") is not None:
                    vlm_db_curve.append(float(fr["db_sim"]))

            z_mean = ve.get("zarr_mean_sim")
            d_mean = ve.get("db_mean_sim")
            a_mean = ve.get("zarr_attr_mean_sim")
            margin = ve.get("margin_db_minus_zarr")
            if d_mean is None or z_mean is None:
                vlm_pick = "not_scored"
                vlm_correct = None
            else:
                adj_margin = float(margin) - length_bias
                if abs(adj_margin) <= 0.020:
                    vlm_pick = "tie"
                elif adj_margin > 0:
                    vlm_pick = "db_right"
                else:
                    vlm_pick = "zarr_right"
                gt = spec["adjudicationGroundTruth"]
                if gt in ("db_right", "zarr_right"):
                    vlm_correct = bool(vlm_pick == gt)
                elif gt == "both_ok":
                    vlm_correct = bool(vlm_pick == "tie")
                else:
                    vlm_correct = None
            vlm_adj = {
                "modelId": model_id,
                "zarrMeanSim": z_mean,
                "dbMeanSim": d_mean,
                "zarrAttrMeanSim": a_mean,
                "marginDbMinusZarr": margin,
                "vlmPick": vlm_pick,
                "vlmCorrectVsVisualTruth": vlm_correct,
                "directionTest": ve.get("direction_probe"),
            }
        else:
            vlm_adj = {
                "modelId": model_id,
                "zarrMeanSim": None,
                "dbMeanSim": None,
                "zarrAttrMeanSim": None,
                "marginDbMinusZarr": None,
                "vlmPick": "not_scored",
                "vlmCorrectVsVisualTruth": None,
                "directionTest": None,
            }

        # Build CaseSpan list
        sp_sub = sp_df[sp_df["episode_hash"] == eh].set_index("span_idx")
        case_spans: list[dict[str, Any]] = []
        for s_obj in snapped_anns:
            si = int(s_obj["index"])
            st = int(s_obj["start_idx"])
            en = int(s_obj["end_idx"])
            sn_st = int(s_obj["snapped_start_idx"])
            sn_en = int(s_obj["snapped_end_idx"])
            sc, ec = max(0, st), min(T, en)
            sl = slice(sc, ec)

            if si in sp_sub.index:
                sr = sp_sub.loc[si]
                l_tip = float(sr["l_tip_path_m"])
                r_tip = float(sr["r_tip_path_m"])
                l_oov = float(sr["l_oov_frac"])
                r_oov = float(sr["r_oov_frac"])
                idle_f = float(sr["idle_strict_frac"])
                p90_s = float(max(sr["l_vc_p90"], sr["r_vc_p90"]))
                n_clauses = int(sr["n_clauses"])
                slam_j = int(sr["slam_jump_frames"])
            else:
                l_tip = span_tips_path_length(kin["tl_c_sm"][sl], kin["pres_l"][sl])
                r_tip = span_tips_path_length(kin["tr_c_sm"][sl], kin["pres_r"][sl])
                l_oov = float(kin["oov_l"][sl].mean()) if ec > sc else 0.0
                r_oov = float(kin["oov_r"][sl].mean()) if ec > sc else 0.0
                idle_f = float(kin["strict_idle"][sl].mean()) if ec > sc else 0.0
                p90_s = float(np.percentile(kin["vmax"][sl], 90)) if ec > sc else 0.0
                n_clauses = 1
                slam_j = int(kin["head_jump"][sl].sum()) if ec > sc else 0

            lat_cls, lat_ratio = classify_laterality(l_tip, r_tip, l_oov, r_oov, idle_f)
            enriched = enrich_caption_with_laterality(s_obj["text"], lat_cls, l_tip, r_tip, l_oov, r_oov)

            br = brec_by_si.get(si)
            b_spd = round(br["before"]["v_b"], 3) if br is not None else None
            sn_spd = round(br["after"]["v_b"], 3) if br is not None else None

            flags: list[str] = []
            if RE_EXACT_NON_ACTION.match(s_obj["text"]) and (idle_f == 0.0 or max(l_tip, r_tip) >= 0.20):
                flags.append("false_no_action")
            if max(l_oov, r_oov) > 0.0:
                flags.append("ghost_oov")
            if br is not None and br["before"]["is_peak_split"]:
                flags.append("peak_split")
            elif br is not None and br["before"]["is_high_vel_cut"]:
                flags.append("high_vel_cut")
            if lat_cls in ("left_dominant", "right_dominant"):
                flags.append("unimanual_omits_hand")
            if n_clauses >= 3:
                flags.append("compound_3plus")
            if (en - st) / float(fps) < 0.7:
                flags.append("truncated_short")
            if slam_j > 0:
                flags.append("slam_jump")
            if en >= T:
                flags.append("eos_off_by_one")

            vlm_sp_sim = None
            if ve is not None:
                vlm_sp_sim = ve.get("span_mean_sims", {}).get(str(si))

            case_spans.append(
                {
                    "index": si,
                    "text": s_obj["text"],
                    "startIdx": st,
                    "endIdx": en,
                    "startSec": round(st / float(fps), 2),
                    "endSec": round(en / float(fps), 2),
                    "durationSec": round((en - st) / float(fps), 2),
                    "snappedStartIdx": sn_st,
                    "snappedEndIdx": sn_en,
                    "snappedStartSec": round(sn_st / float(fps), 2),
                    "snappedEndSec": round(sn_en / float(fps), 2),
                    "leftTipPathM": round(l_tip, 3),
                    "rightTipPathM": round(r_tip, 3),
                    "lateralityClass": lat_cls,
                    "lateralityRatio": round(lat_ratio, 2),
                    "enrichedCaption": enriched,
                    "leftOovFrac": round(l_oov, 4),
                    "rightOovFrac": round(r_oov, 4),
                    "strictIdleFrac": round(idle_f, 4),
                    "p90SpeedMs": round(p90_s, 3),
                    "boundarySpeedAtEndMs": b_spd,
                    "snappedSpeedAtEndMs": sn_spd,
                    "flags": flags,
                    "vlmSpanMeanSim": vlm_sp_sim,
                }
            )

        # Render crisp 480x270 frames for MP4-backed featured cases
        case_frames: list[dict[str, Any]] = []
        if mp4 is not None and spec["framesSpec"]:
            # For 69b92ded, replace f=1650 with the exact snapped frame of span 7->8!
            frames_req = list(spec["framesSpec"])
            if eh == "69b92dedfe5dea81e8054629" and 7 in brec_by_si:
                sn_f = int(brec_by_si[7]["snapped_frame"])
                sn_v = brec_by_si[7]["after"]["v_b"]
                frames_req[1] = (sn_f, f"Span 7->8: DP-snapped trough (f={sn_f}, {sn_v:.2f} m/s)", "boundary_after")

            clamped_reqs = [(min(max(0, f), T - 1), lbl, role) for f, lbl, role in frames_req]
            decoded = _decode_frames_pyav(mp4, [f for f, _, _ in clamped_reqs])

            for fidx, lbl, role in clamped_reqs:
                if fidx not in decoded:
                    continue
                fname = f"{eh[:8]}_f{fidx}.jpg"
                out_p = FRAMES_OUT_DIR / fname
                render_clean_frame(decoded[fidx], kin, fidx, out_p)
                rendered_files.add(fname)

                # Nearest SigLIP frame score
                s_z, s_d = None, None
                if vlm_frame_lookup:
                    nearest_fi = min(vlm_frame_lookup.keys(), key=lambda x: abs(x - fidx))
                    if abs(nearest_fi - fidx) <= 45:
                        s_z = vlm_frame_lookup[nearest_fi].get("zarr_sim")
                        s_d = vlm_frame_lookup[nearest_fi].get("db_sim")

                case_frames.append(
                    {
                        "frameIdx": int(fidx),
                        "timeSec": round(fidx / float(fps), 2),
                        "label": lbl,
                        "role": role,
                        "imageUrl": f"frames/{fname}",
                        "leftSpeedMs": round(float(kin["vl"][fidx]), 3),
                        "rightSpeedMs": round(float(kin["vr"][fidx]), 3),
                        "leftInView": int(kin["nin_l"][fidx]),
                        "rightInView": int(kin["nin_r"][fidx]),
                        "siglipZarrSim": s_z,
                        "siglipDbSim": s_d,
                    }
                )

        db_task = str(ex_r["exp_task"]).strip() if (ex_r is not None and pd.notna(ex_r["exp_task"])) else None
        db_desc = (
            str(ex_r["exp_task_description"]).strip()
            if (ex_r is not None and pd.notna(ex_r["exp_task_description"]))
            else None
        )
        db_objs = (
            [o.strip() for o in str(ex_r["exp_objects"]).split(",") if o.strip()]
            if (ex_r is not None and pd.notna(ex_r["exp_objects"]))
            else []
        )
        zarr_td = kin["task_description"] or None

        cases_out.append(
            {
                "hash": eh,
                "shortHash": eh[:8],
                "title": spec["title"],
                "primaryDefectTag": spec["primaryDefectTag"],
                "failureClass": spec["failureClass"],
                "generation": str(ep_r["generation"]),
                "subset": str(ep_r["subset"]),
                "activeInDb": bool(int(ep_r["active_in_db"]) == 1),
                "totalFrames": int(T),
                "arrayLength": int(kin["array_length"]),
                "durationSec": round(T / float(fps), 2),
                "meckaExplorerUrl": f"https://partners.mecka.ai/egoverse?lab=mecka&search={eh}",
                "meckaVideoUrl": None,
                "summary": spec["summary"],
                "dbTask": db_task,
                "dbDescription": db_desc,
                "dbObjects": db_objs,
                "zarrTaskDescription": zarr_td,
                "visualGroundTruthVerdict": spec["visualGroundTruthVerdict"],
                "adjudicationGroundTruth": spec["adjudicationGroundTruth"],
                "vlmAdjudication": vlm_adj,
                "eosProbe": eos_probe,
                "timelineSec": timeline_sec,
                "leftSpeedCurveMs": left_curve,
                "rightSpeedCurveMs": right_curve,
                "maxSpeedCurveMs": max_curve,
                "oovCurve": oov_curve,
                "vlmTimesSec": vlm_times,
                "vlmZarrCurve": vlm_zarr_curve,
                "vlmDbCurve": vlm_db_curve,
                "spans": case_spans,
                "frames": case_frames,
            }
        )

    # Ensure every adjudication thumbnail (including the 4 clean extras) is rendered cleanly
    for aspec in ADJUDICATION_SPECS:
        eh = aspec["hash"]
        tf = int(aspec["thumbFrame"])
        fname = f"{eh[:8]}_f{tf}.jpg"
        if fname in rendered_files:
            continue
        mp4 = find_mp4(eh)
        if mp4 is None:
            continue
        kin = load_zarr_episode(find_zarr(eh))
        fidx = min(max(0, tf), kin["T"] - 1)
        dec = _decode_frames_pyav(mp4, [fidx])
        if fidx in dec:
            render_clean_frame(dec[fidx], kin, fidx, FRAMES_OUT_DIR / fname)
            rendered_files.add(fname)

    return cases_out


def build_episodes_table(
    ep_df: pd.DataFrame,
    sp_df: pd.DataFrame,
    tr_df: pd.DataFrame,
    ex_df: pd.DataFrame,
    per_ep_flags: dict[str, list[str]],
    vlm_cache: dict[str, Any],
) -> list[dict[str, Any]]:
    """Build compact 493-row EpisodeRow array conforming 100% to SCHEMA.md (ZERO PII)."""
    featured_set = {s["hash"] for s in FEATURED_CASE_SPECS}
    vlm_eps = vlm_cache.get("episodes", {})
    ex_ov_map = {
        r["episode_hash"]: (
            round(float(r["td_token_recall_in_ann"]), 3)
            if pd.notna(r["td_token_recall_in_ann"])
            else None
        )
        for _, r in ex_df.iterrows()
    }

    sp_df = sp_df.copy()
    sp_df["text_str"] = sp_df["text"].fillna("").astype(str).str.strip()
    sp_groups = sp_df.groupby("episode_hash")
    tr_groups = tr_df.groupby("episode_hash")

    rows: list[dict[str, Any]] = []
    for _, er in ep_df.iterrows():
        eh = str(er["episode_hash"])
        gen = str(er["generation"])
        sub = str(er["subset"])
        T = int(er["T"])
        ann_n = int(er["ann_n"])

        # Read exact array_length from Zarr store (super fast, reads only zarr.json metadata!)
        zp = find_zarr(eh)
        arr_meta_path = zp / "obs_head_pose" / "zarr.json"
        if arr_meta_path.is_file():
            with open(arr_meta_path, "r", encoding="utf-8") as fm:
                arr_len = int(json.load(fm)["shape"][0])
        else:
            arr_len = T

        # EOS bug status
        if ann_n == 0:
            eos_status = "no_annotations"
            dropped = 0
        elif int(er["ann_oob_end_n"]) > 0:
            eos_status = "oob_legacy"
            ep_sp = sp_groups.get_group(eh)
            dropped = int(ep_sp[ep_sp["end_idx"] >= T]["clamped_frames"].sum())
        elif int(er["ann_end_eq_T_n"]) > 0:
            if arr_len > T:
                eos_status = "zero_padded_eos"
                dropped = 0
            else:
                eos_status = "index_error_drop"
                ep_sp = sp_groups.get_group(eh)
                dropped = int(ep_sp[ep_sp["end_idx"] >= T]["clamped_frames"].sum())
        else:
            eos_status = "ok"
            dropped = 0

        # Per-episode span & transition aggregates
        if eh in sp_groups.groups:
            gs = sp_groups.get_group(eh)
            max_oov = round(float(gs["any_oov_frac"].max()), 4)
            active_ge1 = gs[
                (gs["clamped_frames"] >= 30)
                & (np.maximum(gs["l_tip_path_m"], gs["r_tip_path_m"]) >= 0.15)
            ]
            if len(active_ge1):
                ratios = (np.maximum(active_ge1["l_tip_path_m"], active_ge1["r_tip_path_m"]) + 0.01) / (
                    np.minimum(active_ge1["l_tip_path_m"], active_ge1["r_tip_path_m"]) + 0.01
                )
                dom2x = int((ratios >= 2.0).sum())
            else:
                dom2x = 0
            na_sp = gs[gs["text_str"].str.match(RE_EXACT_NON_ACTION, na=False)]
            na_act = int(
                (
                    (na_sp["idle_strict_frac"] == 0.0)
                    | (np.maximum(na_sp["l_tip_path_m"], na_sp["r_tip_path_m"]) >= 0.20)
                ).sum()
            )
            comp = int((gs["n_clauses"] >= 3).sum())
        else:
            max_oov = 0.0
            dom2x = 0
            na_act = 0
            comp = 0

        if eh in tr_groups.groups:
            gt = tr_groups.get_group(eh)
            hv_cnt = int(gt["is_high_vel_cut"].sum())
            pk_cnt = int(gt["is_peak_split"].sum())
        else:
            hv_cnt = 0
            pk_cnt = 0

        # Task label (Explorer task > Zarr task_name if not 'debug' > Zarr task_desc snippet > subset)
        exp_t = str(er["exp_task"]).strip() if pd.notna(er["exp_task"]) else ""
        tn_a = str(er["task_name_attr"]).strip() if pd.notna(er["task_name_attr"]) else ""
        td_a = str(er["task_desc_attr"]).strip() if pd.notna(er["task_desc_attr"]) else ""
        if exp_t:
            task_lbl = exp_t
        elif tn_a and tn_a.lower() != "debug":
            task_lbl = tn_a
        elif td_a:
            task_lbl = (td_a[:48] + "...") if len(td_a) > 51 else td_a
        else:
            task_lbl = f"{sub}_unlabeled"

        vlm_mean = vlm_eps[eh]["zarr_mean_sim"] if eh in vlm_eps else None

        rows.append(
            {
                "hash": eh,
                "shortHash": eh[:8],
                "generation": gen,
                "subset": sub,
                "activeInDb": bool(int(er["active_in_db"]) == 1),
                "totalFrames": T,
                "arrayLength": arr_len,
                "durationSec": round(float(er["duration_s"]), 2),
                "spanCount": ann_n,
                "coverage": round(float(er["ann_coverage"]), 4),
                "trailingGapSec": round(float(er["ann_trailing_gap_s"]), 3),
                "hasLocalMp4": bool(int(er["has_mp4"]) == 1),
                "hasCaseDetail": bool(eh in featured_set),
                "taskLabel": task_lbl,
                "placeholderHeadPose": bool(int(er["head_constant"]) == 1),
                "eosBugStatus": eos_status,
                "droppedFramesIfUnpatched": int(dropped),
                "maxOovFrac": max_oov,
                "highVelCutCount": hv_cnt,
                "peakSplitCount": pk_cnt,
                "dominant2xSpans": dom2x,
                "noActionActiveSpans": na_act,
                "compoundSpans": comp,
                "linterFlags": per_ep_flags.get(eh, []),
                "vlmMeanSim": vlm_mean,
                "dbZarrOverlap": ex_ov_map.get(eh),
            }
        )

    return rows
