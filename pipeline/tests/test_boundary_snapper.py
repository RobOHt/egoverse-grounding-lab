"""Tests for the DP Kinematics-Anchored Boundary Snapper invariants and real speed reduction."""
from __future__ import annotations

import numpy as np

from egoverse_grounding.boundary_snapper import evaluate_boundary, snap_episode_boundaries
from egoverse_grounding.kinematics import load_zarr_episode
from egoverse_grounding.paths import find_zarr


def test_snapper_synthetic_peak_to_trough():
    """Synthetic Gaussian velocity peak at boundary f=100 snaps cleanly to low-velocity trough."""
    T = 240
    t = np.arange(T, dtype=np.float64)
    # Sharp peak right at frame 100, flat trough away from 100
    vmax = 0.04 + 0.90 * np.exp(-0.5 * ((t - 100.0) / 8.0) ** 2)
    spans = [
        {"index": 0, "start_idx": 0, "end_idx": 100, "text": "pick object"},
        {"index": 1, "start_idx": 100, "end_idx": 240, "text": "place object"},
    ]
    snapped, brecs = snap_episode_boundaries(vmax, spans, fps=30, window_sec=1.0, min_span_frames=15)
    assert len(brecs) == 1
    br = brecs[0]
    assert abs(br["shift_frames"]) <= 30
    assert br["after"]["v_b"] < 0.15
    assert br["after"]["v_b"] < br["before"]["v_b"] * 0.25
    assert snapped[0]["snapped_end_idx"] == snapped[1]["snapped_start_idx"] == br["snapped_frame"]


def test_snapper_invariants_on_real_episodes():
    """Verify monotonicity, min_span_frames=15, bounded shift <= W, and speed drop on real Mecka Zarrs."""
    for ep_hash in ("69b92dedfe5dea81e8054629", "696ac826ba086f973109c984"):
        kin = load_zarr_episode(find_zarr(ep_hash))
        T, fps = kin["T"], kin["fps"]
        anns = kin["annotations"]
        for W in (0.25, 0.5, 1.0, 1.5):
            snapped, brecs = snap_episode_boundaries(
                kin["vmax"], anns, fps=fps, window_sec=W, min_span_frames=15
            )
            W_frames = int(round(W * fps))
            # Check bounded shift & non-increasing mean boundary speed
            before_vs = [b["before"]["v_b"] for b in brecs]
            after_vs = [b["after"]["v_b"] for b in brecs]
            assert np.mean(after_vs) <= np.mean(before_vs)
            for b in brecs:
                assert abs(b["shift_frames"]) <= W_frames
                assert 0 <= b["snapped_frame"] < T

            # Check strict monotonicity and min duration on all snapped spans
            for i, s in enumerate(snapped):
                orig_len = min(T, s["end_idx"]) - max(0, s["start_idx"])
                new_len = min(T, s["snapped_end_idx"]) - max(0, s["snapped_start_idx"])
                assert new_len >= min(15, max(1, orig_len))
                if i > 0:
                    assert s["snapped_start_idx"] >= snapped[i - 1]["snapped_end_idx"]


def test_real_peak_split_69b92ded_f1680_significantly_reduced():
    """Verified worst MP4 peak cut f=1680 (1.02 m/s) drops below 0.25 m/s after W=1.0s snapping."""
    kin = load_zarr_episode(find_zarr("69b92dedfe5dea81e8054629"))
    _, brecs = snap_episode_boundaries(kin["vmax"], kin["annotations"], fps=30, window_sec=1.0, min_span_frames=15)
    b7 = next(b for b in brecs if b["orig_frame"] == 1680)
    assert b7["before"]["v_b"] > 0.90
    assert b7["before"]["is_peak_split"] is True
    assert b7["after"]["v_b"] < 0.25
    assert b7["after"]["b_pct"] < 0.30
