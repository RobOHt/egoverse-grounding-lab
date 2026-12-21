# EgoVerse Grounding Lab — Shared Data & UI Schema Contract

All JSON files live in `web/public/data/` and frames live in `web/public/frames/`.
Strict privacy rule: ZERO `operator` IDs or PII appear in any JSON, JSONL, or filename.

## 1. `web/public/data/summary.json`
```ts
export interface SummaryData {
  generatedAt: string;
  corpus: {
    totalEpisodes: number;          // 493
    annotatedEpisodes: number;      // 403
    emptyEpisodes: number;          // 90
    totalSpans: number;             // 2189
    contiguousTransitions: number;  // 1786 (current: 1685)
    currentTransitions: number;     // 1685
    localMp4Matched: number;        // 164
    localMp4Annotated: number;      // 98
    explorerMatchedAnnotated: number; // 38
    meckaDbAnnotatedShare: string;  // "23,289 / 23,289 (100%)"
  };
  boundaryInversion: {
    nWindows: number;               // 1596
    nTransitions: number;           // 1685
    wilcoxonP: number;              // ~2.62e-60
    wilcoxonPDisplay: string;       // "2.6e-60"
    beforeMedianPct: number;        // ~0.648
    beforePeakRatio: number;        // ~1.416
    beforeBoundarySpeedMs: number;  // ~0.174
    beforeBaselineSpeedMs: number;  // ~0.099
    beforeTroughShare: number;      // ~0.140
    beforeHighVelShare: number;     // ~0.230
    beforePeakSplitShare: number;   // ~0.061
    quantization: {
      pct01s: number;               // 0.767
      pct033s: number;              // 0.357
      pct05s: number;               // 0.307
      pct10s: number;               // 0.238
    };
    offsetsSec: number[];           // [-3.0, -2.8, ..., 0.0, ..., +3.0]
    beforeCurveRawMs: number[];
    beforeCurveNorm: number[];
    beforeDiffTextNorm: number[];
    beforeSameTextNorm: number[];
    snappedByWindow: Record<string, {
      windowSec: number;
      afterMedianPct: number;
      afterBoundarySpeedMs: number;
      afterTroughShare: number;
      afterHighVelShare: number;
      afterPeakSplitShare: number;
      medianShiftSec: number;
      meanShiftSec: number;
      afterCurveRawMs: number[];
      afterCurveNorm: number[];
    }>;
  };
  laterality: {
    totalSpans: number;             // 2189
    explicitHandMentions: number;   // 1
    explicitHandPct: number;        // 0.000457
    activeCurrentSpans: number;     // 1893
    dominant2xCount: number;        // 621
    dominant2xPct: number;          // 0.328
    dominant3xCount: number;        // 317
    dominant3xPct: number;          // 0.167
    dominant5xCount: number;        // 105
    dominant5xPct: number;          // 0.055
    leftDominant2x: number;         // 138
    rightDominant2x: number;        // 483
    bimanualCount: number;
    ghostOovSpans: number;          // 39
    nearStaticSpans: number;
  };
  eosBug: {
    affectedAnnotatedEps: number;   // 306
    totalAnnotatedEps: number;      // 403
    unpaddedAffectedEps: number;    // 162
    unpaddedTotalEps: number;       // 259
    droppedCurrentFrames: number;   // 79876
    totalCurrentAnnotatedFrames: number; // 621246
    droppedCurrentPct: number;      // 0.1286
    paddedMonoZeroEosEps: number;   // 135
    totalMonoEps: number;           // 144
    interiorCaptionLeaks: number;   // 1786
  };
  noActionAudit: {
    totalSpans: number;             // 13
    zeroIdleCount: number;          // 10
    over20cmPathCount: number;      // 11
    medianTipPathM: number;         // 0.465
    medianP90SpeedMs: number;       // 0.293
  };
  linterSummary: Array<{
    ruleId: string;
    name: string;
    category: "visible_omission" | "silent_substitution" | "temporal_boundary" | "contract_schema";
    caughtByUpstreamValidate: boolean;
    failedEpisodes: number;
    totalCheckedEpisodes: number;
    failedSpans: number;
    description: string;
  }>;
  vlmModel: {
    modelId: string;                // e.g. "google/siglip-base-patch16-224"
    episodesScored: number;
    framesScored: number;
    device: string;
  };
  conceptContext: {
    meckaOverallPct: number;        // 79.5
    astraMaxOverallPct: number;     // 43.5
    productionTargetPct: number;    // 95.0
    categories: Array<{
      label: string;
      meckaErrorFreePct: number;
      astraErrorFreePct: number;
      meckaErrorPct: number;
    }>;
  };
}
```

## 2. `web/public/data/episodes.json`
Array of all 493 episodes (compact, zero operator IDs):
```ts
export interface EpisodeRow {
  hash: string;
  shortHash: string;
  generation: "current" | "legacy" | "mono";
  subset: "sample49" | "freeform" | "flagship" | "mono";
  activeInDb: boolean;
  totalFrames: number;
  arrayLength: number;
  durationSec: number;
  spanCount: number;
  coverage: number;
  trailingGapSec: number;
  hasLocalMp4: boolean;
  hasCaseDetail: boolean;
  taskLabel: string;
  placeholderHeadPose: boolean;
  eosBugStatus: "ok" | "index_error_drop" | "zero_padded_eos" | "oob_legacy" | "no_annotations";
  droppedFramesIfUnpatched: number;
  maxOovFrac: number;
  highVelCutCount: number;
  peakSplitCount: number;
  dominant2xSpans: number;
  noActionActiveSpans: number;
  compoundSpans: number;
  linterFlags: string[];
  vlmMeanSim: number | null;
  dbZarrOverlap: number | null;
}
```

## 3. `web/public/data/cases.json`
Array of 16 deep-dive visually verified episodes (every featured case):
```ts
export interface CaseSpan {
  index: number;
  text: string;
  startIdx: number;
  endIdx: number;
  startSec: number;
  endSec: number;
  durationSec: number;
  snappedStartIdx: number;
  snappedEndIdx: number;
  snappedStartSec: number;
  snappedEndSec: number;
  leftTipPathM: number;
  rightTipPathM: number;
  lateralityClass: "left_dominant" | "right_dominant" | "bimanual" | "ghost_oov" | "near_static";
  lateralityRatio: number;
  enrichedCaption: string;
  leftOovFrac: number;
  rightOovFrac: number;
  strictIdleFrac: number;
  p90SpeedMs: number;
  boundarySpeedAtEndMs: number | null;
  snappedSpeedAtEndMs: number | null;
  flags: string[];
  vlmSpanMeanSim: number | null;
}

export interface CaseFrame {
  frameIdx: number;
  timeSec: number;
  label: string;
  role: "context" | "boundary_before" | "boundary_after" | "defect" | "eos_bug";
  imageUrl: string; // relative path "frames/..."
  leftSpeedMs: number;
  rightSpeedMs: number;
  leftInView: number; // 0..21
  rightInView: number; // 0..21
  siglipZarrSim: number | null;
  siglipDbSim: number | null;
}

export interface CaseEpisode {
  hash: string;
  shortHash: string;
  title: string;
  primaryDefectTag:
    | "peak_velocity_cut"
    | "false_no_action"
    | "ghost_oov_hand"
    | "zarr_hallucination"
    | "db_hallucination"
    | "direction_reversal"
    | "eos_zero_padding"
    | "slam_jump_in_span"
    | "micro_motion_caveat"
    | "truncated_span";
  failureClass: "visible_omission" | "silent_substitution" | "temporal_boundary" | "loader_corruption" | "caveat";
  generation: "current" | "mono";
  subset: string;
  activeInDb: boolean;
  totalFrames: number;
  arrayLength: number;
  durationSec: number;
  meckaExplorerUrl: string;
  meckaVideoUrl: string | null;
  summary: string;
  dbTask: string | null;
  dbDescription: string | null;
  dbObjects: string[];
  zarrTaskDescription: string | null;
  visualGroundTruthVerdict: string;
  adjudicationGroundTruth: "zarr_right" | "db_right" | "both_wrong" | "both_ok" | "not_applicable";
  vlmAdjudication: {
    modelId: string;
    zarrMeanSim: number | null;
    dbMeanSim: number | null;
    zarrAttrMeanSim: number | null;
    marginDbMinusZarr: number | null;
    vlmPick: "db_right" | "zarr_right" | "tie" | "not_scored";
    vlmCorrectVsVisualTruth: boolean | null;
    directionTest: {
      forwardPrompt: string;
      reversePrompt: string;
      forwardSim: number;
      reverseSim: number;
      delta: number;
      staticVlmBlind: boolean;
    } | null;
  };
  eosProbe: {
    status: "index_error_drop" | "zero_padded_eos" | "ok";
    terminalSpanIdx: number;
    exclusiveEndIdx: number;
    unpatchedReadIdx: number;
    patchedReadIdx: number;
    unpatchedResult: string;
    patchedResult: string;
    interiorLeakExample: {
      boundaryFrame: number;
      spanText: string;
      unpatchedEosText: string;
      patchedEosText: string;
    } | null;
  };
  // Downsampled 2 Hz synchronized signal curves for fast smooth SVG plotting
  timelineSec: number[];
  leftSpeedCurveMs: number[];
  rightSpeedCurveMs: number[];
  maxSpeedCurveMs: number[];
  oovCurve: number[]; // 0 = both in view, 1 = one hand OOV, 2 = both OOV
  vlmTimesSec: number[];
  vlmZarrCurve: number[];
  vlmDbCurve: number[];
  spans: CaseSpan[];
  frames: CaseFrame[];
}
```

## 4. `web/public/data/benchmark.json`
Real 6-defect planted & cross-modal verifier benchmark (Kinematics-Only vs SigLIP-Only vs Fused):
```ts
export interface VerifierDefectRow {
  defectId: "false_no_action" | "ghost_oov" | "span_collapse" | "wrong_hand" | "boundary_shift" | "wrong_object";
  label: string;
  taxonomy: "visible_omission" | "silent_substitution" | "temporal_boundary";
  nPositives: number;
  nNegatives: number;
  kinematicsAuroc: number;
  vlmAuroc: number;
  fusedAuroc: number;
  kinematicsRecallAt5Fpr: number;
  vlmRecallAt5Fpr: number;
  fusedRecallAt5Fpr: number;
  whyModalitiesComplement: string;
  samples: Array<{
    id: string;
    episodeHash: string;
    isDefect: boolean;
    kinScore: number;   // 0..1 defect probability/score
    vlmScore: number;   // 0..1 defect probability/score
    fusedScore: number; // 0..1 defect probability/score
    note: string;
  }>;
}

export interface AdjudicationItem {
  id: string;
  episodeHash: string;
  shortHash: string;
  dbTask: string;
  dbDescription: string;
  zarrCaptionsPreview: string;
  zarrAttrDescription: string;
  tokenOverlap: number;
  siglipDbSim: number;
  siglipZarrSim: number;
  siglipMargin: number;
  vlmPick: "db_right" | "zarr_right" | "tie";
  visualAuditLabel: "db_right" | "zarr_right" | "both_ok" | "both_wrong";
  auditReason: string;
  frameUrl: string | null;
  hasDirectionTrap: boolean;
}

export interface BenchmarkData {
  modelId: string;
  seed: number;
  cleanPoolEpisodes: number;
  scoredMp4Episodes: number;
  overall: {
    kinematicsMacroAuroc: number;
    vlmMacroAuroc: number;
    fusedMacroAuroc: number;
    omissionFusedAuroc: number;
    silentSubFusedAuroc: number;
  };
  defects: VerifierDefectRow[];
  adjudicationItems: AdjudicationItem[];
  directionTrapSummary: {
    testedEpisodes: number;
    meanAbsDelta: number;
    correctDirectionCount: number;
    conclusion: string;
  };
}
```

## 5. `web/public/data/dpo_pairs.json`
Real DPO preference pairs & GRPO reward decomposition from Mecka EgoVerse episodes:
```ts
export interface DpoPair {
  pairId: string;
  episodeHash: string;
  shortHash: string;
  pairType:
    | "boundary_snap"
    | "laterality_enrichment"
    | "hallucination_adjudication"
    | "false_no_action_repair"
    | "eos_goal_repair"
    | "mono_substep_flag";
  timeWindowSec: [number, number];
  frameUrl: string | null;
  promptSummary: string;
  chosen: {
    text: string;
    startIdx: number;
    endIdx: number;
    rewards: {
      boundary: number;
      laterality: number;
      visibility: number;
      semantic: number;
      contract: number;
    };
  };
  rejected: {
    text: string;
    startIdx: number;
    endIdx: number;
    rewards: {
      boundary: number;
      laterality: number;
      visibility: number;
      semantic: number;
      contract: number;
    };
  };
  rationale: string;
}

export interface DpoDataset {
  totalPairs: number;
  defaultWeights: {
    boundary: number;
    laterality: number;
    visibility: number;
    semantic: number;
    contract: number;
  };
  byType: Record<string, number>;
  jsonlUrl: string; // "data/dpo_pairs.jsonl"
  pairs: DpoPair[];
}
```

## 6. `web/public/data/patch.json`
```ts
export interface PatchData {
  repo: string;          // "GaTech-RL2/EgoVerse"
  baseCommit: string;    // "9a4194b"
  targetFile: string;    // "egomimic/rldb/zarr/zarr_dataset_action_expert.py"
  patchFile: string;     // "patches/zarr_action_expert_eos_fix.patch"
  unifiedDiff: string;
  pytestSummary: {
    passed: number;
    failed: number;
    cases: Array<{
      name: string;
      status: "passed";
      detail: string;
    }>;
  };
  liveProbes: Array<{
    episodeHash: string;
    generation: string;
    totalFrames: number;
    arrayLength: number;
    spanCount: number;
    bugMode: "IndexError -> silent frame drop" | "Silent all-zero padded EOS goal" | "Next-span EOS caption leak";
    unpatchedBehavior: string;
    patchedBehavior: string;
    framesRecovered: number;
  }>;
}
```
