"""3D camera-frame kinematics, 640x360 OOV projection, and strict-idle detectors.

Pure NumPy/SciPy primitives mirroring EgoVerse Mecka Zarr v3 conventions:
  - poses: (T, 7) xyz + wxyz quaternion in SLAM world frame (metres)
  - obs_head_pose: T_world_camera with optical axes (+x right, +y down, +z forward),
    so p_cam = R^T (p_world - t)
  - keypoints: (T, 63) -> (T, 21, 3) MANO/MediaPipe joint layout
    (0 wrist, tips = [4, 8, 12, 16, 20])
  - intrinsics project p_cam onto 640x360 image coordinates.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation as R

IMG_W, IMG_H = 640, 360
TIPS_IDX = [4, 8, 12, 16, 20]
FINGER_EDGES = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 9), (9, 10), (10, 11), (11, 12),
    (0, 13), (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20),
]


def runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Return list of (start_idx, length) for consecutive True runs."""
    mask = np.asarray(mask, dtype=bool)
    if not mask.any():
        return []
    d = np.diff(np.concatenate([[0], mask.astype(np.int8), [0]]))
    starts = np.flatnonzero(d == 1)
    ends = np.flatnonzero(d == -1)
    return list(zip(starts.tolist(), (ends - starts).tolist()))


def quat_wxyz_to_rot(q: np.ndarray) -> R:
    """Convert (..., 4) wxyz quaternions to scipy Rotation; zero rows -> identity."""
    q = np.asarray(q, dtype=np.float64)
    n = np.linalg.norm(q, axis=-1, keepdims=True)
    q = np.where(n == 0, np.array([1.0, 0.0, 0.0, 0.0]), q / np.where(n == 0, 1.0, n))
    return R.from_quat(q[..., [1, 2, 3, 0]])


def to_camera(head: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Transform world points (T, N, 3) into camera frame of obs_head_pose (T, 7)."""
    Rm = quat_wxyz_to_rot(head[:, 3:7]).as_matrix()
    return np.einsum("tji,tnj->tni", Rm, pts - head[:, None, :3])


def present_mask(x: np.ndarray) -> np.ndarray:
    """True for rows that are finite and not all zeros."""
    flat = x.reshape(len(x), -1)
    return np.isfinite(flat).all(axis=1) & ~np.all(flat == 0, axis=1)


def smooth(x: np.ndarray, k: int) -> np.ndarray:
    """Centred moving average along axis 0 using edge padding."""
    if k <= 1 or len(x) < 2:
        return x
    kernel = np.ones(k, dtype=np.float64) / k
    pad = k // 2
    xp = np.pad(x, [(pad, k - 1 - pad)] + [(0, 0)] * (x.ndim - 1), mode="edge")
    return np.apply_along_axis(lambda v: np.convolve(v, kernel, mode="valid"), 0, xp)


def net_speed(p: np.ndarray, pres: np.ndarray, fps: int) -> np.ndarray:
    """Net displacement over a centred 1 s window (m/s)."""
    T = len(p)
    h = max(1, fps // 2)
    idx = np.arange(T)
    lo = np.clip(idx - h, 0, T - 1)
    hi = np.clip(idx + h, 0, T - 1)
    span = np.maximum(hi - lo, 1) / float(fps)
    v = np.linalg.norm(p[hi] - p[lo], axis=1) / span
    return np.where(pres[lo] & pres[hi], v, np.nan)


def articulation_speed(k3: np.ndarray, pres: np.ndarray, fps: int) -> np.ndarray:
    """Max 1 s net change of a fingertip relative to wrist (m/s)."""
    rel = k3[:, TIPS_IDX] - k3[:, [0]]
    return np.nanmax(
        np.stack([net_speed(rel[:, j], pres, fps) for j in range(5)], axis=1),
        axis=1,
    )


def project_camera_points(
    cam_pts: np.ndarray, K: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Project camera-frame (T, 21, 3) joints into 640x360 image coordinates."""
    z = cam_pts[..., 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        u = K[0, 0] * cam_pts[..., 0] / z + K[0, 2]
        v = K[1, 1] * cam_pts[..., 1] / z + K[1, 2]
    in_img = (z > 0.01) & (u >= 0.0) & (u < IMG_W) & (v >= 0.0) & (v < IMG_H)
    n_in = in_img.sum(axis=1)
    return u, v, z, in_img, n_in


def span_path_length(pos: np.ndarray, pres: np.ndarray) -> float:
    """Cumulative 3D path length (m) across valid adjacent frames."""
    if len(pos) < 2:
        return 0.0
    both = pres[1:] & pres[:-1]
    if not both.any():
        return 0.0
    steps = np.linalg.norm(np.diff(pos, axis=0), axis=1)
    return float(steps[both].sum())


def span_tips_path_length(tips_sm: np.ndarray, pres: np.ndarray) -> float:
    """Max across 5 fingertips of cumulative 3D camera-frame path length (m)."""
    if len(tips_sm) < 2:
        return 0.0
    both = pres[1:] & pres[:-1]
    if not both.any():
        return 0.0
    # tips_sm shape (L, 5, 3)
    steps = np.linalg.norm(np.diff(tips_sm, axis=0), axis=2)  # (L-1, 5)
    per_tip = steps[both].sum(axis=0)
    return float(per_tip.max())


def compute_episode_kinematics(
    head: np.ndarray,
    kl_raw: np.ndarray,
    kr_raw: np.ndarray,
    K: np.ndarray | None,
    fps: int = 30,
) -> dict[str, Any]:
    """Compute full per-frame camera-frame speeds, projections, and strict idle mask."""
    T = len(head)
    kl = kl_raw.reshape(T, 21, 3).astype(np.float64)
    kr = kr_raw.reshape(T, 21, 3).astype(np.float64)
    head = head.astype(np.float64)

    pres_l = present_mask(kl)
    pres_r = present_mask(kr)

    cam_l = to_camera(head, kl)
    cam_r = to_camera(head, kr)

    wl_c_sm = smooth(cam_l[:, 0], 5)
    wr_c_sm = smooth(cam_r[:, 0], 5)
    tl_c_sm = smooth(cam_l[:, TIPS_IDX, :], 5)
    tr_c_sm = smooth(cam_r[:, TIPS_IDX, :], 5)

    vl = np.zeros(T, dtype=np.float64)
    vr = np.zeros(T, dtype=np.float64)
    if T > 1:
        vl[:-1] = np.linalg.norm(np.diff(wl_c_sm, axis=0), axis=1) * fps
        vl[-1] = vl[-2]
        vr[:-1] = np.linalg.norm(np.diff(wr_c_sm, axis=0), axis=1) * fps
        vr[-1] = vr[-2]
    vl = np.where(pres_l, vl, 0.0)
    vr = np.where(pres_r, vr, 0.0)
    vmax = np.maximum(vl, vr)

    if K is not None:
        ul, vimg_l, zl, _, nin_l = project_camera_points(cam_l, K)
        ur, vimg_r, zr, _, nin_r = project_camera_points(cam_r, K)
        oov_l = pres_l & (nin_l == 0)
        oov_r = pres_r & (nin_r == 0)
    else:
        ul = vimg_l = zl = ur = vimg_r = zr = None
        nin_l = np.full(T, 21, dtype=np.int32)
        nin_r = np.full(T, 21, dtype=np.int32)
        oov_l = np.zeros(T, dtype=bool)
        oov_r = np.zeros(T, dtype=bool)

    net_l = net_speed(kl[:, 0], pres_l, fps)
    net_r = net_speed(kr[:, 0], pres_r, fps)
    art_l = articulation_speed(kl, pres_l, fps)
    art_r = articulation_speed(kr, pres_r, fps)
    fastest_net = np.fmax(net_l, net_r)
    fastest_art = np.fmax(art_l, art_r)
    strict_idle = (np.nan_to_num(fastest_net, nan=np.inf) < 0.03) & (
        np.nan_to_num(fastest_art, nan=np.inf) < 0.02
    )

    head_step = np.linalg.norm(np.diff(head[:, :3], axis=0), axis=1) if T > 1 else np.zeros(0)
    head_rot = quat_wxyz_to_rot(head[:, 3:7])
    head_ang = (
        np.degrees((head_rot[1:] * head_rot[:-1].inv()).magnitude())
        if T > 1
        else np.zeros(0)
    )
    head_jump = np.zeros(T, dtype=bool)
    if T > 1:
        head_jump[1:] = (head_step > 0.10) | (head_ang > 10.0)
    head_constant = bool(T > 1 and np.all(np.diff(head, axis=0) == 0))

    return {
        "T": T,
        "fps": fps,
        "pres_l": pres_l,
        "pres_r": pres_r,
        "cam_l": cam_l,
        "cam_r": cam_r,
        "wl_c_sm": wl_c_sm,
        "wr_c_sm": wr_c_sm,
        "tl_c_sm": tl_c_sm,
        "tr_c_sm": tr_c_sm,
        "vl": vl,
        "vr": vr,
        "vmax": vmax,
        "ul": ul,
        "vimg_l": vimg_l,
        "zl": zl,
        "nin_l": nin_l,
        "ur": ur,
        "vimg_r": vimg_r,
        "zr": zr,
        "nin_r": nin_r,
        "oov_l": oov_l,
        "oov_r": oov_r,
        "strict_idle": strict_idle,
        "head_jump": head_jump,
        "head_step": head_step,
        "head_constant": head_constant,
    }


def decode_zarr_annotations(store: Any) -> list[dict[str, Any]]:
    """Decode annotation_v1 JSON records from a zarr group."""
    if "annotations" not in store.array_keys():
        return []
    raw_anns = store["annotations"][:]
    parsed: list[dict[str, Any]] = []
    for idx, raw in enumerate(raw_anns):
        while isinstance(raw, np.ndarray):
            raw = raw.item() if raw.shape == () else raw.flat[0]
        if isinstance(raw, (bytes, bytearray, np.bytes_)):
            rec = json.loads(bytes(raw).decode("utf-8"))
        else:
            rec = json.loads(raw)
        if isinstance(rec, dict) and isinstance(rec.get("text"), str):
            parsed.append(
                {
                    "index": idx,
                    "text": rec["text"].strip(),
                    "start_idx": int(rec["start_idx"]),
                    "end_idx": int(rec["end_idx"]),
                }
            )
    return parsed


def load_zarr_episode(zarr_path: str | Path) -> dict[str, Any]:
    """Load an EgoVerse Zarr v3 store (strictly stripping any PII/operator attrs)."""
    import zarr  # local import so unit tests in torch-only env can import kinematics

    g = zarr.open_group(str(zarr_path), mode="r")
    attrs = dict(g.attrs)
    T = int(attrs["total_frames"])
    fps = int(attrs.get("fps") or 30)
    array_length = int(g["obs_head_pose"].shape[0])
    head = np.asarray(g["obs_head_pose"][:T], dtype=np.float64)
    kl = np.asarray(g["left.obs_keypoints"][:T], dtype=np.float64)
    kr = np.asarray(g["right.obs_keypoints"][:T], dtype=np.float64)
    intr = attrs.get("intrinsics") or {}
    K = None
    if intr:
        mat = intr.get("front_1") or next(iter(intr.values()))
        K = np.array(mat, dtype=np.float64)[:, :3]
    kin = compute_episode_kinematics(head, kl, kr, K, fps=fps)
    kin["array_length"] = array_length
    kin["annotations"] = decode_zarr_annotations(g)
    kin["task_description"] = (attrs.get("task_description") or "").strip()
    kin["task_name"] = (attrs.get("task_name") or "").strip()
    kin["K"] = K
    return kin
