"""Central path configuration for EgoVerse Grounding Lab.

All prior Mecka AI research directories are treated as strictly READ-ONLY.
All generated artifacts are written inside `egoverse-grounding-lab/`.
"""
from __future__ import annotations

import os
from pathlib import Path

# Project directories (read/write)
PROJECT_ROOT = Path(__file__).resolve().parents[2]
PIPELINE_ROOT = PROJECT_ROOT / "pipeline"
CACHE_DIR = PIPELINE_ROOT / "cache"
PATCHES_DIR = PROJECT_ROOT / "patches"
WEB_PUBLIC_DIR = PROJECT_ROOT / "web" / "public"
DATA_OUT_DIR = WEB_PUBLIC_DIR / "data"
FRAMES_OUT_DIR = WEB_PUBLIC_DIR / "frames"

# Read-only external Mecka EgoVerse local assets (NEVER write to these!)
_RESUME_ROOT = Path(r"C:\Users\robin\Desktop\Personal (Work Mac)\Resume")
EVALS_EGOVERSE_DIR = (
    _RESUME_ROOT
    / "Mecka AI - Member of Technical Staff Evals and Data Quality"
    / "research"
    / "data"
    / "egoverse"
)
ZARR_META_DIR = EVALS_EGOVERSE_DIR / "zarr_meta"
EVALS_PREVIEWS_DIR = EVALS_EGOVERSE_DIR / "previews"
UPSTREAM_REPO_DIR = EVALS_EGOVERSE_DIR / "repo_EgoVerse"
UPSTREAM_ACTION_EXPERT_PY = (
    UPSTREAM_REPO_DIR / "egomimic" / "rldb" / "zarr" / "zarr_dataset_action_expert.py"
)

PLATFORM_SAMPLES_DIR = (
    _RESUME_ROOT
    / "Mecka AI - Member of Technical Staff Data Platform"
    / "research"
    / "data-samples"
)
EXPLORER_PREVIEWS_DIR = PLATFORM_SAMPLES_DIR / "egoverse-explorer-previews"
EXPLORER_PAGES_DIR = PLATFORM_SAMPLES_DIR / "egoverse-explorer-mecka-lab"

MULTIMODAL_DATA_DIR = (
    _RESUME_ROOT
    / "Mecka AI - Member of Technical Staff Multimodal Foundation Models"
    / "research"
    / "data"
)

# Python interpreters
ZARR_PYTHON = (
    _RESUME_ROOT
    / "Mecka AI - Member of Technical Staff Evals and Data Quality"
    / "research"
    / "scripts"
    / "egoverse_quality"
    / ".venv"
    / "Scripts"
    / "python.exe"
)
AI_PYTHON = Path(r"C:\Users\robin\anaconda3\envs\ai\python.exe")


def find_zarr(ep_hash: str) -> Path:
    """Locate a downloaded read-only .zarr store by episode hash."""
    for sub in ("sample49", "freeform", "flagship", "mono"):
        p = ZARR_META_DIR / sub / f"{ep_hash}.zarr"
        if p.is_dir():
            return p
    raise FileNotFoundError(f"No Zarr store found for episode {ep_hash}")


def find_mp4(ep_hash: str) -> Path | None:
    """Locate a local read-only preview MP4 by episode hash, or return None."""
    candidates = [
        EXPLORER_PREVIEWS_DIR / f"{ep_hash}.mp4",
        EVALS_PREVIEWS_DIR / f"{ep_hash}_video.mp4",
        EVALS_PREVIEWS_DIR / f"{ep_hash}.mp4",
    ]
    for c in candidates:
        if c.is_file():
            return c
    return None


def ensure_output_dirs() -> None:
    for d in (CACHE_DIR, PATCHES_DIR, DATA_OUT_DIR, FRAMES_OUT_DIR):
        os.makedirs(d, exist_ok=True)
