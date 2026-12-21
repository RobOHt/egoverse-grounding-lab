"""End-to-end SCHEMA.md conformance, frame asset integrity, and strict zero-PII tests."""
from __future__ import annotations

import json
import re
from pathlib import Path

from egoverse_grounding.paths import DATA_OUT_DIR, FRAMES_OUT_DIR, PATCHES_DIR, WEB_PUBLIC_DIR


def _load(name: str):
    p = DATA_OUT_DIR / name
    assert p.is_file(), f"Missing artifact: {p}"
    return json.loads(p.read_text(encoding="utf-8"))


def test_summary_json_conforms_to_schema():
    s = _load("summary.json")
    for k in (
        "generatedAt",
        "corpus",
        "boundaryInversion",
        "laterality",
        "eosBug",
        "noActionAudit",
        "linterSummary",
        "vlmModel",
        "conceptContext",
    ):
        assert k in s, f"Missing summary key: {k}"

    assert s["corpus"]["totalEpisodes"] == 493
    assert s["corpus"]["annotatedEpisodes"] == 403
    assert s["corpus"]["totalSpans"] == 2189
    assert s["corpus"]["explorerMatchedAnnotated"] == 38

    bi = s["boundaryInversion"]
    assert len(bi["offsetsSec"]) == 31
    assert len(bi["beforeCurveRawMs"]) == 31
    assert len(bi["beforeCurveNorm"]) == 31
    assert bi["beforePeakRatio"] > 1.35
    for w_key in ("0.25", "0.5", "0.75", "1.0", "1.5"):
        assert w_key in bi["snappedByWindow"]
        sw = bi["snappedByWindow"][w_key]
        assert len(sw["afterCurveRawMs"]) == 31
        assert len(sw["afterCurveNorm"]) == 31
        assert sw["afterBoundarySpeedMs"] < bi["beforeBoundarySpeedMs"]
        assert sw["afterTroughShare"] > bi["beforeTroughShare"]

    assert s["eosBug"]["droppedCurrentFrames"] == 79876
    assert s["eosBug"]["paddedMonoZeroEosEps"] == 135
    assert len(s["linterSummary"]) == 10


def test_episodes_and_cases_json_conform_to_schema():
    eps = _load("episodes.json")
    assert len(eps) == 493
    req_ep_keys = {
        "hash", "shortHash", "generation", "subset", "activeInDb", "totalFrames",
        "arrayLength", "durationSec", "spanCount", "coverage", "trailingGapSec",
        "hasLocalMp4", "hasCaseDetail", "taskLabel", "placeholderHeadPose",
        "eosBugStatus", "droppedFramesIfUnpatched", "maxOovFrac", "highVelCutCount",
        "peakSplitCount", "dominant2xSpans", "noActionActiveSpans", "compoundSpans",
        "linterFlags", "vlmMeanSim", "dbZarrOverlap",
    }
    for row in eps:
        assert req_ep_keys.issubset(row.keys())

    cases = _load("cases.json")
    assert len(cases) == 16
    assert sum(1 for r in eps if r["hasCaseDetail"]) == 16
    for c in cases:
        for k in (
            "hash", "shortHash", "title", "primaryDefectTag", "failureClass",
            "generation", "subset", "activeInDb", "totalFrames", "arrayLength",
            "durationSec", "meckaExplorerUrl", "summary", "visualGroundTruthVerdict",
            "adjudicationGroundTruth", "vlmAdjudication", "eosProbe",
            "timelineSec", "leftSpeedCurveMs", "rightSpeedCurveMs",
            "maxSpeedCurveMs", "oovCurve", "spans", "frames",
        ):
            assert k in c, f"Case {c.get('shortHash')} missing {k}"
        if c["generation"] == "current":
            assert len(c["frames"]) >= 4
            for fr in c["frames"]:
                fp = WEB_PUBLIC_DIR / fr["imageUrl"]
                assert fp.is_file() and fp.stat().st_size > 1000, f"Missing frame {fp}"


def test_benchmark_and_dpo_artifacts_valid():
    bm = _load("benchmark.json")
    assert len(bm["defects"]) == 6
    assert len(bm["adjudicationItems"]) == 14
    assert bm["overall"]["fusedMacroAuroc"] > bm["overall"]["kinematicsMacroAuroc"]
    assert bm["overall"]["fusedMacroAuroc"] > bm["overall"]["vlmMacroAuroc"]
    for d in bm["defects"]:
        assert 0.0 <= d["kinematicsAuroc"] <= 1.0
        assert 0.0 <= d["vlmAuroc"] <= 1.0
        assert 0.0 <= d["fusedAuroc"] <= 1.0
        assert len(d["samples"]) == d["nPositives"] + d["nNegatives"]
    for item in bm["adjudicationItems"]:
        if item["frameUrl"]:
            assert (WEB_PUBLIC_DIR / item["frameUrl"]).is_file()

    dpo = _load("dpo_pairs.json")
    assert dpo["totalPairs"] >= 48
    assert len(dpo["pairs"]) == dpo["totalPairs"]
    assert len(dpo["byType"]) == 6

    jsonl_path = DATA_OUT_DIR / "dpo_pairs.jsonl"
    assert jsonl_path.is_file()
    lines = [json.loads(line) for line in jsonl_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(lines) == dpo["totalPairs"]

    # Check total frames folder size compact (< 4 MB)
    total_frame_bytes = sum(p.stat().st_size for p in FRAMES_OUT_DIR.glob("*.jpg"))
    assert 100_000 < total_frame_bytes < 4_500_000


def test_strict_zero_pii_and_no_operator_ids():
    """Strict privacy rule: ZERO operator IDs or operator fields anywhere in public outputs or patch."""
    forbidden_patterns = [
        re.compile(r'"operator[_A-Za-z]*"', re.I),
        re.compile(r'\boperator_id\b', re.I),
        re.compile(r'\boperatorId\b'),
        re.compile(r'\boperator\b', re.I),
    ]
    files_to_scan = list(DATA_OUT_DIR.glob("*.json")) + list(DATA_OUT_DIR.glob("*.jsonl")) + list(PATCHES_DIR.glob("*.patch"))
    assert len(files_to_scan) >= 8
    for fp in files_to_scan:
        assert "operator" not in fp.name.lower()
        text = fp.read_text(encoding="utf-8")
        for pat in forbidden_patterns:
            m = pat.search(text)
            assert m is None, f"Forbidden PII/operator token {m.group(0)!r} found in {fp.name}"
