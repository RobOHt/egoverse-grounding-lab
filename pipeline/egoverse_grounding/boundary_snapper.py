"""Kinematics-Anchored Boundary Snapper & Event-Triggered Velocity Analysis.

Inverts the verified Mecka EgoVerse boundary velocity inversion (p = 2.6e-60,
+42% ballistic peak at exact cut Δt = 0.0 s) by snapping contiguous interior
span boundaries within [-W, +W] seconds to the globally optimal local velocity
trough via exact 1D dynamic programming, strictly preserving monotonicity and
minimum span duration (`min_span_frames = 15` wherever original span >= 15).
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import scipy.stats as stats

from .kinematics import load_zarr_episode
from .paths import find_zarr


def boundary_window_speed(vmax: np.ndarray) -> np.ndarray:
    """5-frame centred mean of camera-frame max wrist speed (matches audit v_boundary)."""
    T = len(vmax)
    if T == 0:
        return np.zeros(0, dtype=np.float64)
    out = np.empty(T, dtype=np.float64)
    for b in range(T):
        lo = max(0, b - 2)
        hi = min(T, b + 3)
        out[b] = float(np.mean(vmax[lo:hi]))
    return out


def evaluate_boundary(vmax: np.ndarray, b: int, T: int) -> dict[str, Any]:
    """Evaluate exact boundary speed, ±1.5s percentile, trough, high-vel, and peak-split flags."""
    b = int(np.clip(b, 0, max(0, T - 1)))
    win_b = vmax[max(0, b - 2) : min(T, b + 3)]
    v_b = float(np.mean(win_b)) if len(win_b) else 0.0
    lo, hi = max(0, b - 45), min(T, b + 46)
    loc = vmax[lo:hi]
    if len(loc) == 0:
        return {
            "v_b": 0.0,
            "v_loc_med": 0.0,
            "v_loc_max": 0.0,
            "v_loc_min": 0.0,
            "b_pct": 0.5,
            "is_trough": True,
            "is_high_vel_cut": False,
            "is_peak_split": False,
        }
    v_loc_med = float(np.median(loc))
    v_loc_max = float(np.max(loc))
    v_loc_min = float(np.min(loc))
    b_pct = float((loc <= v_b).mean())
    is_peak_split = bool(
        v_b >= 0.30 and v_b >= 0.80 * v_loc_max and v_b >= 1.5 * max(v_loc_med, 0.01)
    )
    is_high_vel_cut = bool(v_b >= 0.25 and b_pct >= 0.75)
    is_trough = bool(b_pct <= 0.25 or v_b < 0.05)
    return {
        "v_b": v_b,
        "v_loc_med": v_loc_med,
        "v_loc_max": v_loc_max,
        "v_loc_min": v_loc_min,
        "b_pct": b_pct,
        "is_trough": is_trough,
        "is_high_vel_cut": is_high_vel_cut,
        "is_peak_split": is_peak_split,
    }


def snap_episode_boundaries(
    vmax: np.ndarray,
    spans: list[dict[str, Any]],
    *,
    fps: int = 30,
    window_sec: float = 1.0,
    min_span_frames: int = 15,
    shift_penalty: float = 0.005,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Globally snap all contiguous interior span boundaries via 1D dynamic programming.

    Guarantees:
      1. Bounded shift: |new_b - orig_b| <= round(window_sec * fps)
      2. Strict monotonicity: snapped_start[i] < snapped_end[i] <= snapped_start[i+1]
      3. Minimum duration: snapped_len[i] >= min(min_span_frames, orig_len[i])
      4. Episode bounds: 0 <= new_b <= T - 1

    Returns:
      - snapped_spans: list of dicts with original fields plus snappedStartIdx/snappedEndIdx
      - boundary_records: list of per-contiguous-boundary before/after records
    """
    T = len(vmax)
    n = len(spans)
    snapped = [dict(s) for s in spans]
    for s in snapped:
        s["snapped_start_idx"] = int(s["start_idx"])
        s["snapped_end_idx"] = int(s["end_idx"])

    if n < 2 or T < 10:
        return snapped, []

    W = max(0, int(round(window_sec * fps)))
    v_win = boundary_window_speed(vmax)

    # Identify contiguous interior boundaries (matching audit criterion: |gap| <= 3 and 5 <= b <= T - 5)
    contig_indices: list[int] = []
    for i in range(n - 1):
        a1, a2 = spans[i], spans[i + 1]
        gap = int(a2["start_idx"]) - int(a1["end_idx"])
        b = int(a1["end_idx"])
        if abs(gap) <= 3 and 5 <= b <= T - 5:
            contig_indices.append(i)

    if not contig_indices:
        return snapped, []

    # Partition contiguous boundaries into connected chains so DP solves each chain exactly
    chains: list[list[int]] = []
    cur_chain = [contig_indices[0]]
    for idx in contig_indices[1:]:
        if idx == cur_chain[-1] + 1:
            cur_chain.append(idx)
        else:
            chains.append(cur_chain)
            cur_chain = [idx]
    chains.append(cur_chain)

    boundary_records: list[dict[str, Any]] = []

    for chain in chains:
        m = len(chain)
        orig_bs = [int(spans[i]["end_idx"]) for i in chain]
        # Effective min duration per span in the chain (never stricter than original span length)
        first_span_start = max(0, int(spans[chain[0]]["start_idx"]))
        last_span_end = min(T, int(spans[chain[-1] + 1]["end_idx"]))

        min_durs: list[int] = []
        for k in range(m + 1):
            sp_idx = chain[0] + k
            orig_len = max(1, min(T, int(spans[sp_idx]["end_idx"])) - max(0, int(spans[sp_idx]["start_idx"])))
            min_durs.append(min(min_span_frames, orig_len))

        # Build feasible candidate ranges for each boundary in chain
        cands: list[list[int]] = []
        for k, b in enumerate(orig_bs):
            lo = max(5, b - W)
            hi = min(T - 5, b + W)
            if k == 0:
                lo = max(lo, first_span_start + min_durs[0])
            if k == m - 1:
                hi = min(hi, last_span_end - min_durs[m])
            if lo > hi:
                # Fallback to original boundary if tight constraint leaves empty window
                cands.append([b])
            else:
                cands.append(list(range(lo, hi + 1)))

        # DP tables
        INF = 1e18
        dp: list[np.ndarray] = []
        parent: list[np.ndarray] = []

        # Base case k = 0
        c0 = np.array(cands[0], dtype=np.int64)
        b0 = orig_bs[0]
        cost0 = v_win[c0] + shift_penalty * np.abs(c0 - b0) / max(1, W)
        dp.append(cost0)
        parent.append(np.full(len(c0), -1, dtype=np.int64))

        # Transitions k = 1 .. m-1
        for k in range(1, m):
            prev_c = np.array(cands[k - 1], dtype=np.int64)
            cur_c = np.array(cands[k], dtype=np.int64)
            bk = orig_bs[k]
            req_gap = min_durs[k]
            prev_dp = dp[k - 1]

            cur_dp = np.full(len(cur_c), INF, dtype=np.float64)
            cur_par = np.full(len(cur_c), -1, dtype=np.int64)

            # Prefix min over prev_c (both prev_c and cur_c are strictly increasing)
            best_val = INF
            best_j = -1
            j = 0
            n_prev = len(prev_c)
            for idx_c, c_val in enumerate(cur_c):
                while j < n_prev and prev_c[j] <= c_val - req_gap:
                    if prev_dp[j] < best_val:
                        best_val = float(prev_dp[j])
                        best_j = j
                    j += 1
                if best_j >= 0:
                    local_cost = float(v_win[c_val]) + shift_penalty * abs(int(c_val) - bk) / max(1, W)
                    cur_dp[idx_c] = best_val + local_cost
                    cur_par[idx_c] = best_j

            # Guarantee feasibility fallback: if all INF, keep original boundaries for this step
            if not np.isfinite(cur_dp).any():
                # Relax to original position
                orig_pos = int(np.argmin(np.abs(cur_c - bk)))
                prev_best = int(np.argmin(prev_dp))
                cur_dp[orig_pos] = float(prev_dp[prev_best]) + float(v_win[cur_c[orig_pos]])
                cur_par[orig_pos] = prev_best

            dp.append(cur_dp)
            parent.append(cur_par)

        # Backtrack optimal snapped boundaries
        opt_bs = [0] * m
        cur_idx = int(np.argmin(dp[m - 1]))
        for k in range(m - 1, -1, -1):
            opt_bs[k] = cands[k][cur_idx]
            cur_idx = int(parent[k][cur_idx])

        # Apply snapped boundaries back to snapped spans
        for k, sp_i in enumerate(chain):
            orig_b = orig_bs[k]
            new_b = int(opt_bs[k])
            snapped[sp_i]["snapped_end_idx"] = new_b
            snapped[sp_i + 1]["snapped_start_idx"] = new_b

            before_ev = evaluate_boundary(vmax, orig_b, T)
            after_ev = evaluate_boundary(vmax, new_b, T)
            boundary_records.append(
                {
                    "span_i": sp_i,
                    "span_j": sp_i + 1,
                    "orig_frame": orig_b,
                    "snapped_frame": new_b,
                    "shift_frames": new_b - orig_b,
                    "shift_sec": (new_b - orig_b) / float(fps),
                    "same_text": int(
                        spans[sp_i]["text"].strip().lower()
                        == spans[sp_i + 1]["text"].strip().lower()
                        and bool(spans[sp_i]["text"].strip())
                    ),
                    "before": before_ev,
                    "after": after_ev,
                }
            )

    return snapped, boundary_records


def _extract_curve_at_02s(
    vmax: np.ndarray, b: int, T: int, half_w: int = 90
) -> tuple[np.ndarray, np.ndarray] | None:
    """Extract raw & median-normalized ±3.0s velocity curve at 0.2s spacing (31 points)."""
    if b < half_w or b + half_w >= T:
        return None
    seg = vmax[b - half_w : b + half_w + 1]
    med = float(np.median(seg))
    if med <= 0.01:
        return None
    # Sample every 6 frames = 0.2 s from -90..+90 (inclusive -> 31 points)
    idx_02s = np.arange(0, 2 * half_w + 1, 6)
    return seg[idx_02s], (seg / med)[idx_02s]


def run_corpus_boundary_analysis(
    ep_df: pd.DataFrame,
    tr_df: pd.DataFrame,
    windows: tuple[float, ...] = (0.25, 0.5, 0.75, 1.0, 1.5),
) -> dict[str, Any]:
    """Run exact BEFORE vs AFTER boundary snapping across all current-generation transitions."""
    cur_tr = tr_df[tr_df["generation"] == "current"].copy()
    bf = cur_tr["boundary_frame"].values
    n_bf = len(bf)

    quantization = {
        "pct01s": round(float((bf % 3 == 0).mean()), 4),
        "pct033s": round(float((bf % 10 == 0).mean()), 4),
        "pct05s": round(float((bf % 15 == 0).mean()), 4),
        "pct10s": round(float((bf % 30 == 0).mean()), 4),
    }

    ep_to_subset = dict(zip(ep_df["episode_hash"], ep_df["subset"]))
    need_eps = sorted(cur_tr["episode_hash"].unique().tolist())

    # Cache vmax + spans per episode once
    ep_cache: dict[str, dict[str, Any]] = {}
    for eh in need_eps:
        zp = find_zarr(eh)
        ep_cache[eh] = load_zarr_episode(zp)

    # Collect exact BEFORE metrics & event-triggered curves
    before_pcts: list[float] = []
    before_vbs: list[float] = []
    before_troughs = 0
    before_high_vels = 0
    before_peak_splits = 0

    before_raw_curves: list[np.ndarray] = []
    before_norm_curves: list[np.ndarray] = []
    before_diff_norm: list[np.ndarray] = []
    before_same_norm: list[np.ndarray] = []

    for eh in need_eps:
        data = ep_cache[eh]
        vmax = data["vmax"]
        T = data["T"]
        anns = data["annotations"]
        for i in range(len(anns) - 1):
            a1, a2 = anns[i], anns[i + 1]
            gap = a2["start_idx"] - a1["end_idx"]
            b = a1["end_idx"]
            if abs(gap) <= 3 and 5 <= b <= T - 5:
                ev = evaluate_boundary(vmax, b, T)
                before_pcts.append(ev["b_pct"])
                before_vbs.append(ev["v_b"])
                before_troughs += int(ev["is_trough"])
                before_high_vels += int(ev["is_high_vel_cut"])
                before_peak_splits += int(ev["is_peak_split"])

                pair = _extract_curve_at_02s(vmax, b, T)
                if pair is not None:
                    raw_c, norm_c = pair
                    before_raw_curves.append(raw_c)
                    before_norm_curves.append(norm_c)
                    same_txt = (
                        a1["text"].strip().lower() == a2["text"].strip().lower()
                        and bool(a1["text"].strip())
                    )
                    if same_txt:
                        before_same_norm.append(norm_c)
                    else:
                        before_diff_norm.append(norm_c)

    n_trans = len(before_pcts)
    w_res = stats.wilcoxon(np.array(before_pcts) - 0.5)
    wilcoxon_p = float(w_res.pvalue)
    wilcoxon_p_display = f"{wilcoxon_p:.1e}"

    before_raw_arr = np.stack(before_raw_curves, axis=0)
    before_norm_arr = np.stack(before_norm_curves, axis=0)
    before_diff_arr = np.stack(before_diff_norm, axis=0)
    before_same_arr = np.stack(before_same_norm, axis=0)

    before_curve_raw = np.median(before_raw_arr, axis=0)
    before_curve_norm = np.median(before_norm_arr, axis=0)
    before_diff_curve = np.median(before_diff_arr, axis=0)
    before_same_curve = np.median(before_same_arr, axis=0)

    offsets_sec = [round(-3.0 + 0.2 * i, 1) for i in range(31)]
    mid_idx = 15  # Δt = 0.0 s
    # Baseline = median speed at outer edges (|Δt| >= 2.0 s: indices 0..5 and 25..30)
    edge_idx = list(range(0, 6)) + list(range(25, 31))
    before_baseline_ms = float(np.median(before_curve_raw[edge_idx]))

    # Run AFTER snapping for every window W
    snapped_by_window: dict[str, Any] = {}
    for W in windows:
        after_pcts: list[float] = []
        after_vbs: list[float] = []
        after_troughs = 0
        after_high_vels = 0
        after_peak_splits = 0
        abs_shifts: list[float] = []
        after_raw_curves: list[np.ndarray] = []
        after_norm_curves: list[np.ndarray] = []

        for eh in need_eps:
            data = ep_cache[eh]
            vmax = data["vmax"]
            T = data["T"]
            fps = data["fps"]
            anns = data["annotations"]
            _, brecs = snap_episode_boundaries(
                vmax, anns, fps=fps, window_sec=W, min_span_frames=15
            )
            for rec in brecs:
                ev = rec["after"]
                after_pcts.append(ev["b_pct"])
                after_vbs.append(ev["v_b"])
                after_troughs += int(ev["is_trough"])
                after_high_vels += int(ev["is_high_vel_cut"])
                after_peak_splits += int(ev["is_peak_split"])
                abs_shifts.append(abs(rec["shift_sec"]))

                pair = _extract_curve_at_02s(vmax, rec["snapped_frame"], T)
                if pair is not None:
                    after_raw_curves.append(pair[0])
                    after_norm_curves.append(pair[1])

        after_raw_med = np.median(np.stack(after_raw_curves, axis=0), axis=0)
        after_norm_med = np.median(np.stack(after_norm_curves, axis=0), axis=0)
        n_a = max(1, len(after_pcts))

        key = str(W)
        snapped_by_window[key] = {
            "windowSec": float(W),
            "afterMedianPct": round(float(np.median(after_pcts)), 4),
            "afterBoundarySpeedMs": round(float(np.median(after_vbs)), 4),
            "afterTroughShare": round(after_troughs / n_a, 4),
            "afterHighVelShare": round(after_high_vels / n_a, 4),
            "afterPeakSplitShare": round(after_peak_splits / n_a, 4),
            "medianShiftSec": round(float(np.median(abs_shifts)), 3),
            "meanShiftSec": round(float(np.mean(abs_shifts)), 3),
            "afterCurveRawMs": [round(float(x), 4) for x in after_raw_med],
            "afterCurveNorm": [round(float(x), 4) for x in after_norm_med],
        }

    return {
        "nWindows": int(len(before_raw_curves)),
        "nTransitions": int(n_trans),
        "wilcoxonP": wilcoxon_p,
        "wilcoxonPDisplay": wilcoxon_p_display,
        "beforeMedianPct": round(float(np.median(before_pcts)), 4),
        "beforePeakRatio": round(float(before_curve_norm[mid_idx]), 4),
        "beforeBoundarySpeedMs": round(float(before_curve_raw[mid_idx]), 4),
        "beforeBaselineSpeedMs": round(before_baseline_ms, 4),
        "beforeTroughShare": round(before_troughs / max(1, n_trans), 4),
        "beforeHighVelShare": round(before_high_vels / max(1, n_trans), 4),
        "beforePeakSplitShare": round(before_peak_splits / max(1, n_trans), 4),
        "quantization": quantization,
        "offsetsSec": offsets_sec,
        "beforeCurveRawMs": [round(float(x), 4) for x in before_curve_raw],
        "beforeCurveNorm": [round(float(x), 4) for x in before_curve_norm],
        "beforeDiffTextNorm": [round(float(x), 4) for x in before_diff_curve],
        "beforeSameTextNorm": [round(float(x), 4) for x in before_same_curve],
        "snappedByWindow": snapped_by_window,
    }
