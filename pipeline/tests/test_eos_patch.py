"""Tests for EgoVerse ZarrActionExpertDataset off-by-one EOS bug & unified diff patch."""
from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path

import pytest

from egoverse_grounding.eos_loader_repro import (
    annotation_text_for_frame,
    build_annotation_map_patched,
    build_annotation_map_unpatched,
    probe_zarr_eos,
)
from egoverse_grounding.paths import PATCHES_DIR, UPSTREAM_ACTION_EXPERT_PY, find_zarr


def test_eos_patch_applies_cleanly_to_upstream_file():
    """Verify patches/zarr_action_expert_eos_fix.patch applies cleanly to a temp copy of upstream."""
    patch_path = PATCHES_DIR / "zarr_action_expert_eos_fix.patch"
    assert patch_path.is_file(), "Patch file missing"
    assert UPSTREAM_ACTION_EXPERT_PY.is_file(), "Upstream reference file missing"

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_repo = Path(tmpdir)
        target = tmp_repo / "egomimic" / "rldb" / "zarr" / "zarr_dataset_action_expert.py"
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(UPSTREAM_ACTION_EXPERT_PY, target)

        res = subprocess.run(
            ["git", "apply", "--check", str(patch_path)],
            cwd=str(tmp_repo),
            capture_output=True,
            text=True,
        )
        assert res.returncode == 0, f"git apply --check failed: {res.stderr}"

        res_apply = subprocess.run(
            ["git", "apply", str(patch_path)],
            cwd=str(tmp_repo),
            capture_output=True,
            text=True,
        )
        assert res_apply.returncode == 0, f"git apply failed: {res_apply.stderr}"
        patched_src = target.read_text(encoding="utf-8")
        assert "range(start_idx, end_idx)" in patched_src
        assert 'eos = min(int(ann["end_idx"]) - 1, self._episode_total_frames - 1)' in patched_src


def test_annotation_map_half_open_and_empty_span_skip():
    anns = [
        {"start_idx": 0, "end_idx": 10, "text": "step a"},
        {"start_idx": 10, "end_idx": 10, "text": "empty degenerate"},
        {"start_idx": 10, "end_idx": 25, "text": "step b"},
    ]
    amap_unp = build_annotation_map_unpatched(anns)
    assert 25 in amap_unp  # Buggy inclusive OOB index!

    amap_pat = build_annotation_map_patched(anns, total_frames=20)
    assert 20 not in amap_pat
    assert max(amap_pat.keys()) == 19
    assert amap_pat[9] == 0
    assert amap_pat[10] == 2
    assert 1 not in set(amap_pat.values())  # Empty span skipped


def test_live_zarr_unpadded_index_error_696ac826():
    """Real unpadded episode 696ac826 (T=3283, shape=3283) raises IndexError unpatched, passes patched."""
    pr = probe_zarr_eos(find_zarr("696ac826ba086f973109c984"))
    assert pr["total_frames"] == 3283
    assert pr["array_length"] == 3283
    assert pr["status"] == "index_error_drop"
    assert pr["unpatched_error"] is not None and "IndexError" in pr["unpatched_error"]
    assert pr["patched_read_idx"] == 3282
    assert pr["frames_recovered"] == 943
    assert abs(pr["patched_quat_norm"] - 1.0) < 1e-3


def test_live_zarr_padded_mono_zero_eos_6a118f84():
    """Real padded mono episode 6a118f84 (T=3599, shape=3600) silently reads all-zero EOS unpatched."""
    pr = probe_zarr_eos(find_zarr("6a118f8400bd52fce52cb904"))
    assert pr["total_frames"] == 3599
    assert pr["array_length"] == 3600
    assert pr["status"] == "zero_padded_eos"
    assert pr["unpatched_all_zero"] is True
    assert pr["patched_read_idx"] == 3598
    assert abs(pr["patched_quat_norm"] - 1.0) < 1e-3


def test_live_zarr_interior_caption_leak_69b92ded():
    """Real episode 69b92ded leaks next span's text at interior boundary unpatched; fixed when patched."""
    pr = probe_zarr_eos(find_zarr("69b92dedfe5dea81e8054629"))
    leak = pr["interior_leak_example"]
    assert leak is not None
    assert leak["unpatchedEosText"] != leak["spanText"]
    assert leak["patchedEosText"] == leak["spanText"]
